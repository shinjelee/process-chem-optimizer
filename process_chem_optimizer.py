"""
Multi-objective optimizer combining:
  F1 — maximize reaction plausibility (ffscore): minimize Σ_i∈real  rb[i] / ffscore[i]
  F2 — minimize reaction step count:             minimize Σ_i∈real  rb[i]
  F3 — minimize starting material cost (ppg):    minimize Σ_s∈start ppg[s]      * rb[dummy(s)]
  F4 — minimize solvent greenness penalty:       minimize Σ_i∈real  penalty[i]  * rb[i]
  F5 — maximize atom economy (AE):              minimize Σ_i∈real  (1−AE[i])   * rb[i]

F1, F2, F4, and F5 all act on rb[i] over real reactions and collapse into a
single coefficient per reaction.  F3 acts on rb[dummy(s)] over dummy supply
reactions.

For F4, the top-1 condition set is obtained from the neural-network context
recommender for each reaction.  The second chemical in the 5-item list
[catalyst, solvent1, solvent2, reagent1, reagent2] is taken as the primary
solvent.  Its greenness score is looked up from extended_SMILES_score.csv
(score ∈ {−1 hazard, 0 neutral, +1 safe}) and converted to a penalty
normalized to [0, 1] so that minimizing the penalty favors greener solvents:

    score  →  penalty
      +1   →    0.0   (safe)
       0   →    0.5   (neutral)
      −1   →    1.0   (hazardous)

For F5, atom economy (AE) is calculated purely from the reaction SMILES:
    AE(i) = MW(product) / Σ MW(reactants)   ∈ (0, 1]
    penalty(i) = 1 − AE(i)                  ∈ [0, 1)
No additional model is required.  Note that per-reaction AE is preferred over
per-reaction PMI here because PMI is inherently a route-level cumulative metric
that requires solvent molar quantities (not available from the v1 condition
recommender), whereas AE is a well-established per-step green chemistry metric.

Combined objective (scalarized):
  minimize  Σ_i∈real  [ w1/ffscore[i] + w2 + w4·solvent_penalty[i] + w5·(1−AE[i]) ] * rb[i]
          + Σ_s∈start   w3·ppg[s] * rb[dummy(s)]

Note on scaling:
  - 1/ffscore       is typically in [1, ∞)
  - step count      contributes 1 per reaction
  - ppg             is in $/g units (e.g. 1–100+)
  - solvent penalty is in [0, 1]
  - AE penalty      is in [0, 1)
  Tune w1/w2/w3/w4/w5 to balance the five terms.
"""
import collections
import csv
import os
import tempfile

import networkx as nx
from pulp import LpVariable, LpProblem, LpMinimize, lpSum
from rdkit import Chem
from tqdm import tqdm

import askcos.global_config as gc
from askcos.retrosynthetic.mcts.utils import prune
from askcos.utilities.contexts import clean_contexts
from askcos.utilities.descriptors import molecular_weight_cached


class ReactionGraphOptimizer:
    def __init__(self, condition_recommender=None):
        """Initialize"""
        self.chem_dict_start = None
        self.chem_dict_targ = None
        self.chem_dict_inter = None
        self.chem_le = None
        self.chem_le_rev = None
        self.condition_recommender = condition_recommender

        self.graph = None
        self.rxn_dict = None            # reactions dictionary
        self.target_list = None         # targets list
        self.start_set = None           # starting materials set
        self.ppg_dict = None            # purchase price per gram for starting materials
        self.smiles_score_dict = {}         # canonical SMILES → greenness score {-1, 0, 1}
        self.rxn_solvent_penalty = {}       # reaction SMILES → F4 solvent penalty in [0, 1]
        self.rxn_selected_condition = {}    # reaction SMILES → selected condition [cat, solv1, solv2, rgt1, rgt2]
        self.rxn_ae_penalty = {}            # reaction SMILES → F5 atom economy penalty in [0, 1)

    def load(self):
        """
        Load the neural-network context recommender model.
        Must be called before predict_conditions().
        """
        if self.condition_recommender is None:
            from askcos.synthetic.context.neuralnetwork import NeuralNetContextRecommender
            self.condition_recommender = NeuralNetContextRecommender()
            self.condition_recommender.load_nn_model(
                model_path=gc.NEURALNET_CONTEXT_REC["model_path"],
                info_path=gc.NEURALNET_CONTEXT_REC["info_path"],
                weights_path=gc.NEURALNET_CONTEXT_REC["weights_path"],
            )

    def preprocess_graph(self, targets, graph):
        """
        Preprocess the tree builder graph to extract necessary data from it.

        Args:
            targets (list): list of target molecules' SMILES
            graph (dict): tree builder reaction network in node-link format
        """
        nx_graph = nx.node_link_graph(graph)
        nx_graph = prune(nx_graph, root=targets[0])

        self.graph = nx.node_link_data(nx_graph)
        self.rxn_dict = {}
        self.start_set = set()
        self.ppg_dict = {}

        for node in graph["nodes"]:
            if node["type"] == "reaction":
                rxn = node["id"]
                if rxn not in self.rxn_dict:
                    self.rxn_dict[rxn] = {}
                rcts = rxn.split(">>")[0]
                prd = rxn.split(">>")[1]
                for rct in rcts.split("."):
                    self.rxn_dict[rxn][rct] = -1
                self.rxn_dict[rxn][prd] = 1
                self.rxn_dict[rxn]["plausibility"] = node["plausibility"]

            elif node["type"] == "chemical" and node["terminal"]:
                self.start_set.add(node["id"])
                # purchase_price was renamed from ppg in convert_network_json
                self.ppg_dict[node["id"]] = node.get("purchase_price", 0.0) or 0.0

        self.target_list = targets

    def load_smiles_score(self, csv_path):
        """
        Load a greenness/desirability score table from a CSV file.

        The CSV must have two columns: SMILES and score, where score ∈ {-1, 0, 1}.
          -1 — avoid (hazardous / undesirable)
           0 — neutral
          +1 — preferred (green / desirable)

        SMILES are canonicalized via RDKit so lookups are robust to formatting
        differences.  Rows whose SMILES cannot be parsed are skipped with a
        warning.

        Args:
            csv_path (str): path to the CSV file (e.g. "extended_SMILES_score.csv")
        """
        self.smiles_score_dict = {}
        skipped = 0
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                smi_raw = row["SMILES"].strip()
                mol = Chem.MolFromSmiles(smi_raw)
                if mol is None:
                    print(f"  [load_smiles_score] warning: could not parse '{smi_raw}' — skipped")
                    skipped += 1
                    continue
                canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
                self.smiles_score_dict[canonical] = int(row["score"])
        print(f"Loaded {len(self.smiles_score_dict)} greenness scores "
              f"from '{csv_path}' ({skipped} rows skipped).")

    def predict_conditions(self):
        """
        For each reaction in rxn_dict, query the top-3 recommended condition sets,
        score each by the greenness of its primary solvent (index 1 in the 5-item
        list [catalyst, solvent1, solvent2, reagent1, reagent2]), and select the
        safest candidate.

        Selection rule:
            best score = max(score_0, score_1, score_2)  where score ∈ {-1, 0, +1}
            Ties are broken by model rank (first occurrence wins).

        Score → penalty mapping (normalized to [0, 1]):
            score +1  →  penalty 0.0  (safe)
            score  0  →  penalty 0.5  (neutral)
            score -1  →  penalty 1.0  (hazardous)

        Results are stored in:
            self.rxn_solvent_penalty     — penalty of the selected condition's solvent
            self.rxn_selected_condition  — full condition list of the selected candidate
        Must be called after load() and load_smiles_score().
        """
        if self.condition_recommender is None:
            self.load()

        score_to_penalty = {1: 0.0, 0: 0.5, -1: 1.0}
        self.rxn_solvent_penalty = {}
        self.rxn_selected_condition = {}

        for rxn in tqdm(self.rxn_dict.keys(), desc="predicting conditions"):
            try:
                uncleaned_contexts = self.condition_recommender.get_n_conditions(
                    rxn, n=3, return_separate=True
                )
            except Exception as e:
                print(f"  [predict_conditions] warning: {e} — defaulting to neutral for {rxn[:60]}")
                uncleaned_contexts = []

            # Score each of the (up to 3) candidates by its primary solvent
            candidates = []  # list of (greenness_score, condition_set)
            for cond_set in (uncleaned_contexts or [])[:3]:
                solvent_smi = cond_set[1] if len(cond_set) > 1 else ""
                if solvent_smi:
                    mol = Chem.MolFromSmiles(solvent_smi)
                    canonical = Chem.MolToSmiles(mol, isomericSmiles=False) if mol else solvent_smi
                    raw_score = self.smiles_score_dict.get(canonical, 0)
                else:
                    raw_score = 0  # no solvent → neutral
                candidates.append((raw_score, cond_set))

            if candidates:
                # Pick safest; ties broken by first occurrence (highest model rank)
                best_score, best_cond = max(candidates, key=lambda x: x[0])
            else:
                best_score = 0
                best_cond = []

            self.rxn_solvent_penalty[rxn] = score_to_penalty[best_score]
            self.rxn_selected_condition[rxn] = best_cond

    def calculate_atom_economy(self):
        """
        Calculate atom economy (AE) for each reaction in rxn_dict and store
        the penalty (1 − AE) in self.rxn_ae_penalty.

            AE(i) = MW(product) / Σ MW(reactants)    ∈ (0, 1]
            penalty(i) = 1 − AE(i)                   ∈ [0, 1)

        AE is computed from the reaction SMILES alone using
        molecular_weight_cached — no additional model is required.

        Why AE instead of PMI:
          - PMI is a route-level cumulative metric and requires solvent molar
            quantities, which the v1 condition recommender does not provide.
          - AE is a standard per-reaction green chemistry metric fully
            derivable from SMILES.

        Reactions where MW calculation fails default to penalty = 0.5 (neutral).
        AE values > 1 (possible when unlisted reagents contribute atoms) are
        clamped to 1 so that the penalty stays in [0, 1).
        """
        self.rxn_ae_penalty = {}
        for rxn in self.rxn_dict:
            try:
                rcts_smi, prd_smi = rxn.split(">>")
                mw_product = molecular_weight_cached(prd_smi)
                mw_reactants = sum(
                    molecular_weight_cached(r) for r in rcts_smi.split(".")
                )
                ae = mw_product / mw_reactants if mw_reactants > 0 else 1.0
                self.rxn_ae_penalty[rxn] = 1.0 - min(ae, 1.0)
            except Exception:
                self.rxn_ae_penalty[rxn] = 0.5  # neutral fallback
        print(f"Atom economy penalties computed for {len(self.rxn_ae_penalty)} reactions.")

    def optimize_on_graph(self, weights=None):
        """
        Run multi-objective optimization combining F1, F2, and F3.

        Objective:
            minimize  Σ_i∈real  [ (w1/ffscore[i]) + w2 ] * rb[i]
                    + Σ_s∈start   w3 * ppg[s] * rb[dummy(s)]

        Args:
            weights (list): [w1, w2, w3, w4, w5]
                w1 — weight for reaction plausibility      (F1)
                w2 — weight for reaction step count        (F2)
                w3 — weight for starting material cost     (F3, ppg)
                w4 — weight for solvent greenness penalty  (F4, penalty ∈ [0,1])
                w5 — weight for atom economy penalty       (F5, 1−AE ∈ [0,1))
                Defaults to [0.5, 0.5, 0.5, 0.5, 0.5].
        """
        w1, w2, w3, w4, w5 = [float(w) for w in (weights or [0.5, 0.5, 0.5, 0.5, 0.5])]

        # Build encoded_rxn_dict from rxn_dict
        rxn_le = {}
        encoded_rxn_dict = {}
        for i, (key, value) in enumerate(self.rxn_dict.items()):
            rxn_le[i] = key
            encoded_rxn_dict[i] = dict(value)  # stoichiometry + plausibility
        num_rxns = len(encoded_rxn_dict)

        # Canonical targets
        small_target_dict = set(
            Chem.MolToSmiles(Chem.MolFromSmiles(t), False) for t in self.target_list
        )

        # Construct chemical dictionaries
        chem_dict_start = {}  # starting materials
        chem_dict_targ = {}   # targets
        chem_dict_inter = {}  # intermediates
        chem_le = {}
        chem_le_rev = {}
        _id = 0
        for key, value in encoded_rxn_dict.items():
            for c, stoi in value.items():
                if c == "plausibility":
                    continue
                if c not in chem_le:
                    chem_le[c] = _id
                    chem_le_rev[_id] = c
                    _id += 1
                if c in chem_dict_start:
                    chem_dict_start[c][1].append(key)
                    continue
                elif c in chem_dict_targ:
                    chem_dict_targ[c].append(key)
                    continue
                elif c in chem_dict_inter:
                    if stoi == 1:
                        chem_dict_inter[c][0].append(key)
                    else:
                        chem_dict_inter[c][1].append(key)
                    continue
                elif c in small_target_dict:
                    chem_dict_targ[c] = [key]
                else:
                    if c in self.start_set:
                        chem_dict_start[c] = [[], [key]]
                    else:
                        if stoi == 1:
                            chem_dict_inter[c] = [[key], []]
                        else:
                            chem_dict_inter[c] = [[], [key]]

        self.chem_dict_start = chem_dict_start
        self.chem_dict_targ = chem_dict_targ
        self.chem_dict_inter = chem_dict_inter
        self.chem_le = chem_le
        self.chem_le_rev = chem_le_rev

        # Create dummy reactions (one per starting material) and record ppg cost (F3).
        # rb[dummy_id] = 1 iff the starting material is consumed in the selected pathway.
        dummy_edg_start = len(encoded_rxn_dict)
        _id = dummy_edg_start
        start_cost = {}   # dummy_id → ppg of its starting material
        for key in chem_dict_start.keys():
            encoded_rxn_dict[_id] = {key: 1, "plausibility": 1.0}
            chem_dict_start[key][0].append(_id)
            start_cost[_id] = self.ppg_dict.get(key, 0.0)
            _id += 1
        real_edg  = range(dummy_edg_start)       # real synthesis steps
        dummy_edg = range(dummy_edg_start, _id)  # starting-material supply steps

        # Encode start / intermediate sets
        encoded_start_dict = {chem_le[k]: v for k, v in chem_dict_start.items()}
        inter_set = {chem_le[k] for k in chem_dict_inter}

        print("\n")
        print("number of starting materials: ", len(encoded_start_dict))
        print("number of intermediates:      ", len(inter_set))
        print("number of reactions:          ", num_rxns)
        print("weights — w1 (ffscore): {:.3f}  |  w2 (steps): {:.3f}  |  w3 (ppg): {:.3f}  |  w4 (solvent): {:.3f}  |  w5 (AE): {:.3f}".format(w1, w2, w3, w4, w5))
        print("\n")

        print("*************************************************")
        print("Performing process chemical synthesis planning...")
        print("*************************************************\n")

        # Build condition lookup from the selected condition per reaction
        # (populated by predict_conditions; each entry is the chosen 5-item list
        #  [catalyst, solvent1, solvent2, reagent1, reagent2])
        cond_le = {}      # int → condition chemical SMILES
        cond_le_rev = {}  # condition chemical SMILES → int
        _cid = 0
        for rxn_smiles, cond_set in self.rxn_selected_condition.items():
            for chem in cond_set:
                if chem and chem not in cond_le_rev:
                    cond_le[_cid] = chem
                    cond_le_rev[chem] = _cid
                    _cid += 1

        # LP variables
        r = LpVariable.dicts(
            "flow",
            encoded_rxn_dict.keys(),
            lowBound=0,
            upBound=len(small_target_dict),
            cat="Continuous",
        )
        rb = LpVariable.dicts(
            "reaction",
            encoded_rxn_dict.keys(),
            cat="Binary",
        )
        # m[k] = 1 iff condition chemical k is active in the selected pathway
        m = LpVariable.dicts(
            "cond",
            cond_le.keys(),
            cat="Binary",
        )

        prob = LpProblem("Network analysis", LpMinimize)
        const = len(small_target_dict)

        # Combined objective
        #   F1 term: w1/ffscore[i]         — penalizes low-plausibility reactions
        #   F2 term: w2                    — penalizes each additional reaction step
        #   F4 term: w4·solvent_penalty[i] — penalizes hazardous solvents (∈ [0,1])
        #   F5 term: w5·(1−AE[i])          — penalizes poor atom economy (∈ [0,1))
        # F1, F2, F4, F5 all act on rb[i] over real_edg → one coefficient per reaction.
        #   F3 term: w3·ppg[s]             — penalizes expensive starting materials
        # F3 acts on rb[dummy(s)] over dummy_edg → separate lpSum.
        prob += (
            lpSum([
                (w1 / encoded_rxn_dict[i]["plausibility"]
                 + w2
                 + w4 * self.rxn_solvent_penalty.get(rxn_le[i], 0.5)
                 + w5 * self.rxn_ae_penalty.get(rxn_le[i], 0.5)) * rb[i]
                for i in real_edg
            ])
            + lpSum([w3 * start_cost[i] * rb[i] for i in dummy_edg])
        )

        # Flow constraints: exactly one pathway reaches each target
        for target in tqdm(list(small_target_dict), desc="target constraints"):
            rxn_to_target = [
                k for k, v in encoded_rxn_dict.items() if target in v and v[target] == 1
            ]
            rxn_from_target = [
                k for k, v in encoded_rxn_dict.items() if target in v and v[target] == -1
            ]
            prob += lpSum([r[i] for i in rxn_to_target]) == 1 + lpSum([r[i] for i in rxn_from_target])

        # Intermediate flow conservation: flow in == flow out
        for inter, related_rxns in tqdm(chem_dict_inter.items(), desc="intermediate constraints"):
            prob += lpSum([r[i] for i in related_rxns[0]]) == lpSum([r[j] for j in related_rxns[1]])

        # Starting material flow conservation
        for start, related_rxns in tqdm(chem_dict_start.items(), desc="start constraints"):
            prob += lpSum([r[i] for i in related_rxns[0]]) == lpSum([r[i] for i in related_rxns[1]])

        # Reaction selection: rb[i] = 1 iff r[i] > 0
        for key in tqdm(encoded_rxn_dict.keys(), desc="selection constraints"):
            prob += rb[key] * const >= r[key]
            prob += rb[key] <= r[key]

        # Condition activation: if reaction i is selected, its condition chemicals are active
        for i in real_edg:
            rxn_smiles = rxn_le[i]
            cond_set = self.rxn_selected_condition.get(rxn_smiles, [])
            for chem in cond_set:
                if chem and chem in cond_le_rev:
                    prob += m[cond_le_rev[chem]] >= rb[i]

        print("Optimization problem set up. Solving...")

        with tempfile.TemporaryDirectory() as tmpdir:
            prob.writeLP(os.path.join(tmpdir, "askcos_optimization_prob.lp"))
            prob.solve()

        print("\n")
        print("*************************************************")
        print("Summarizing optimal solution...")
        print("*************************************************\n")

        selected_rxns_id_list = []
        used_start = set()
        for v in prob.variables():
            print(v.name, "=", v.varValue)
            if v.name.startswith("reaction_") and v.varValue is not None and v.varValue > 0.5:
                rxn_no = int(v.name.split("_")[1])
                if rxn_no in real_edg:
                    selected_rxns_id_list.append(rxn_no)
                elif rxn_no in dummy_edg:
                    # dummy reaction is active → its starting material is used
                    smi = next(k for k in encoded_rxn_dict[rxn_no] if k != "plausibility")
                    used_start.add(smi)

        used_inter = set()
        for rxn_id in selected_rxns_id_list:
            for chem in encoded_rxn_dict[rxn_id].keys():
                if chem == "plausibility":
                    continue
                if chem in chem_dict_inter or (
                    chem in chem_dict_targ and encoded_rxn_dict[rxn_id][chem] == -1
                ):
                    used_inter.add(chem)

        # Compute per-objective contributions for reporting
        f1_total = sum(1.0 / encoded_rxn_dict[i]["plausibility"] for i in selected_rxns_id_list)
        f2_total = len(selected_rxns_id_list)
        f3_total = sum(self.ppg_dict.get(s, 0.0) for s in used_start)
        f4_total = sum(self.rxn_solvent_penalty.get(rxn_le[i], 0.5) for i in selected_rxns_id_list)
        f5_total = sum(self.rxn_ae_penalty.get(rxn_le[i], 0.5) for i in selected_rxns_id_list)

        print("number of selected reaction steps:  ", f2_total)
        print("number of starting materials:       ", len(used_start))
        print("number of intermediates:            ", len(used_inter))
        print("F1 (sum of 1/ffscore):              {:.4f}".format(f1_total))
        print("F2 (step count):                    {:d}".format(f2_total))
        print("F3 (total ppg, $/g):                {:.4f}".format(f3_total))
        print("F4 (sum of solvent penalties):       {:.4f}".format(f4_total))
        print("F5 (sum of AE penalties, 1−AE):      {:.4f}".format(f5_total))
        print("weighted objective (w1*F1+w2*F2+w3*F3+w4*F4+w5*F5): {:.4f}".format(
            w1 * f1_total + w2 * f2_total + w3 * f3_total + w4 * f4_total + w5 * f5_total
        ))
        used_cond = {
            cond_le[k]
            for k, var in m.items()
            if var.varValue is not None and var.varValue > 0.5
        }

        print("\nSelected reactions:")
        for rxn_id in selected_rxns_id_list:
            ffs = encoded_rxn_dict[rxn_id]["plausibility"]
            solv = self.rxn_solvent_penalty.get(rxn_le[rxn_id], 0.5)
            ae_p = self.rxn_ae_penalty.get(rxn_le[rxn_id], 0.5)
            cond = self.rxn_selected_condition.get(rxn_le[rxn_id], [])
            print(f"  [{rxn_id}] ffscore={ffs:.4f}  solvent_penalty={solv:.2f}  ae_penalty={ae_p:.4f}  {rxn_le[rxn_id]}")
            print(f"         condition: {cond}")
        print("\nSelected starting materials:")
        for smi in used_start:
            print(f"  ppg={self.ppg_dict.get(smi, 0.0):.2f}  {smi}")
        print(f"\nActive condition chemicals (m=1): {len(used_cond)}")
        for smi in used_cond:
            print(f"  {smi}")


def convert_network_json(data):
    """
    Convert network.json format to networkx node-link format expected by preprocess_graph.

    network.json uses:
      - data['dataGraph']['nodes'] and data['dataGraph']['edges']
      - edges have 'from'/'to' instead of 'source'/'target'
      - nodes use 'ppg' instead of 'purchase_price' and 'ffScore' instead of 'plausibility'
    """
    dg = data["dataGraph"]
    nodes = []
    for node in dg["nodes"]:
        n = dict(node)
        if "ppg" in n:
            n["purchase_price"] = n.pop("ppg")
        if "ffScore" in n:
            n["plausibility"] = n.pop("ffScore")
        nodes.append(n)

    links = [{"source": e["from"], "target": e["to"]} for e in dg["edges"]]

    return {
        "directed": True,
        "multigraph": False,
        "graph": {},
        "nodes": nodes,
        "links": links,
    }


if __name__ == "__main__":
    import json

    targets = ["CN(C)CCOC(c1ccccc1)c1ccccc1"]

    # targets = ["COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"]

    with open(os.path.join("network.json"), "r") as f:
        graph = convert_network_json(json.load(f))

    opt = ReactionGraphOptimizer()
    opt.load_smiles_score(os.path.join("extended_SMILES_score.csv"))  # must come before predict_conditions
    opt.load()                                                         # load condition recommender
    opt.preprocess_graph(targets, graph)
    opt.predict_conditions()                                           # derive F4 solvent penalties
    opt.calculate_atom_economy()                                       # derive F5 AE penalties (no model needed)

    # Equal weighting across all five objectives
    opt.optimize_on_graph(weights=[0.5, 0.5, 0.5, 0.5, 0.5])
