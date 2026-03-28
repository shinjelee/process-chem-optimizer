"""
Multi-objective optimizer combining:
  F1 — maximize reaction feasibility:            minimize Σ_i∈real  (1−feasibility[i]) * rb[i]
  F2 — minimize reaction step count:             minimize Σ_i∈real  rb[i]
  F3 — minimize starting material cost (ppg):    minimize Σ_s∈start ppg[s]      * rb[dummy(s)]
  F4 — minimize solvent greenness penalty:       minimize Σ_i∈real  penalty[i]  * rb[i]
  F5 — maximize atom economy (AE):               minimize Σ_i∈real  (1−AE[i])   * rb[i]

F1, F2, F4, and F5 all act on rb[i] over real reactions and collapse into a
single coefficient per reaction.  F3 acts on rb[dummy(s)] over dummy supply
reactions.

For F4, the top-10 condition set is obtained from the neural-network context
recommender for each reaction.  Its greenness score is looked up from extended_solvent_list.csv
(score ∈ {−1 hazard, 0 neutral, +1 safe}) and converted to a penalty so that minimizing the penalty favors greener solvents:

    score  →  penalty
       -   →    0.0   (no solvent)
      +1   →    1.0   (safe)
       0   →    2.0   (neutral)
      −1   →    3.0   (hazardous)

For F5, atom economy (AE) is calculated purely from the reaction SMILES:
    AE(i) = MW(product) / Σ MW(reactants)   ∈ [0, 1]
    penalty(i) = 1 − AE(i)                  ∈ [0, 1]
No additional model is required.  Note that per-reaction AE is preferred over
per-reaction PMI here because PMI is inherently a route-level cumulative metric
that requires solvent molar quantities (not available from the v1 condition
recommender), whereas AE is a well-established per-step green chemistry metric.

Combined objective (scalarized):
  minimize  Σ_i∈real  [ w1·(1−feasibility[i]) + w2 + w4·solvent_penalty[i] + w5·(1−AE[i]) ] * rb[i]
          + Σ_s∈start   w3·ppg[s] * rb[dummy(s)]

Note on scaling:
  - F1 feasibility penalty      (1−feasibility)/max_steps  ∈ [0, 1]  (normalized by max_steps)
  - F2 step count               (steps − 1)/(max_steps − 1)  ∈ [0, 1]  (normalized by max_steps − 1)
  - F3 route cost               (Σppg − ppg_min)/(n_sm_max·ppg_max − ppg_min)  ∈ [0, 1]  (n_sm_max = max_steps − 2)
  - ppg                         is in $/g units (e.g. 1–100+)
  - F4 solvent penalty          Σpenalty/max_steps  ∈ [0, 1]  (normalized by max_steps)
  - F5 AE penalty               Σ(1−AE)/max_steps  ∈ [0, 1]  (normalized by max_steps)
  Tune w1/w2/w3/w4/w5 to balance the five terms.
"""
import csv
import os
import tempfile
from graphlib import TopologicalSorter
import networkx as nx
from pulp import LpVariable, LpProblem, LpMinimize, lpSum
from rdkit import Chem
from tqdm import tqdm
import askcos.global_config as gc
from askcos.retrosynthetic.mcts.utils import prune
from askcos.utilities.descriptors import molecular_weight_cached

# Prohibited / highly hazardous solvents — hard-override penalty = 1.0
# Sources:
#   ICH Q3C Class 1 (genotoxic / environmental concern)
#   ACS Highly Hazardous (acute toxicity / flammability / carcinogenicity)
# Canonical SMILES are computed at import time via RDKit for reliable comparison.
# Add new entries to _PROHIBITED_SOLVENTS_RAW as needed.
_PROHIBITED_SOLVENTS_RAW = {
    "c1ccccc1",                 # benzene (ICH, ACS)
    "ClC(Cl)(Cl)Cl",            # carbon tetrachloride (ICH, ACS)
    "ClCCCl",                   # 1,2-dichloroethane (ICH, ACS)
    "C=C(Cl)Cl",                # 1,1-dichloroethene (ICH)
    "CC(Cl)(Cl)Cl",             # 1,1,1-trichloroethane (ICH)
    "S=C=S",                    # carbon disulfide (ACS)
    "CCOCC",                    # diethyl ether (ACS)
    "ClCCl",                    # DCM (dichloromethane) (ACS)
    "CN(C)P(=O)(N(C)C)N(C)C",   # HMPA (ACS)
    "C[N+](=O)[O-]",            # nitromethane (ACS)
}
PROHIBITED_SOLVENTS = {
    Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=True)
    for s in _PROHIBITED_SOLVENTS_RAW
    if Chem.MolFromSmiles(s) is not None
}


class ProcessChemOptimizer:
    def __init__(self, condition_recommender=None):
        """Initialize"""
        self.chem_dict_start = None
        self.chem_dict_targ = None
        self.chem_dict_inter = None
        self.chem_le = None
        self.chem_le_rev = None
        self.condition_recommender = condition_recommender

        self.graph = None
        self.rxn_dict = None                # reactions dictionary
        self.target_list = None             # target list
        self.start_set = None               # starting materials set
        self.ppg_dict = None                # purchase price per gram for starting materials
        self.green_score_dict = {}          # solvent SMILES → greenness score {-1, 0, 1}
        self.rxn_solvent_penalty = {}       # reaction SMILES → F4 solvent penalty in [0, 1]
        self.rxn_selected_condition = {}    # reaction SMILES → selected condition [cat, solv1, solv2, rgt1, rgt2, temp]
        self.rxn_ae_penalty = {}            # reaction SMILES → F5 atom economy penalty in [0, 1]
        self.rxn_condition_candidates = {}  # reaction SMILES → [(penalty, cond_list), ...] all candidates
        self.encoded_rxn_dict = {}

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

    def preprocess_graph(self, target, graph):
        """
        Preprocess the tree builder graph to extract necessary data from it.

        Args:
            target (str): target molecule's SMILES
            graph (dict): tree builder reaction network in node-link format
        """
        nx_graph = nx.node_link_graph(graph)
        nx_graph = prune(nx_graph, root=target)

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
                # self.rxn_dict[rxn]["feasibility"] = node["modelMetadata"][0]["normalized_model_score"]
                self.rxn_dict[rxn]["feasibility"] = node.get("ffScore", 0.0)

            elif node["type"] == "chemical" and node["terminal"]:
                self.start_set.add(node["id"])
                self.ppg_dict[node["id"]] = node.get("ppg", 0.0) or 0.0

        self.target_list = target

    def load_green_score(self, csv_path):
        """
        Load a greenness/desirability score table from a CSV file.

        Expected columns: Name, CAS, SMILES, Score, Source
        (as produced by combine_solvent_lists.py from the ACS and GSK solvent lists).
        Score ∈ {-1, 0, 1}:
          -1 — avoid (hazardous / undesirable)
           0 — neutral
          +1 — preferred (green / desirable)

        SMILES are re-canonicalized via RDKit on load so lookups are robust to
        formatting differences.  Rows whose SMILES cannot be parsed are skipped
        with a warning.

        Args:
            csv_path (str): path to the CSV file (e.g. "extended_solvent_list.csv")
        """
        self.green_score_dict = {}
        skipped = 0
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                smi_raw = row["SMILES"].strip()
                mol = Chem.MolFromSmiles(smi_raw)
                if mol is None:
                    print(f"  [load_green_score] warning: could not parse '{smi_raw}' — skipped")
                    skipped += 1
                    continue
                canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
                self.green_score_dict[canonical] = int(row["Score"])
        print(f"Loaded {len(self.green_score_dict)} greenness scores "
              f"from '{csv_path}' ({skipped} rows skipped).")

    def _is_prohibited(self, smi):
        """Return True if smi is a prohibited or highly hazardous solvent."""
        if not smi:
            return False
        mol = Chem.MolFromSmiles(smi)
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True) if mol else smi
        return canonical in PROHIBITED_SOLVENTS

    def _solvent_score(self, smi):
        """Return penalty score for a solvent SMILES on a 0–3 scale.

        0 = no solvent (best), 1 = safe, 2 = neutral (default), 3 = hazardous (worst).
        Maps the raw CSV scores {+1, 0, -1} to the new scale.
        """
        if not smi:
            return 0  # no solvent used — best case
        mol = Chem.MolFromSmiles(smi)
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True) if mol else smi
        raw = self.green_score_dict.get(canonical, 0)  # default neutral
        return {1: 1, 0: 2, -1: 3}[raw]

    def predict_conditions(self):
        """
        For each reaction in rxn_dict, query the top-10 recommended condition sets,
        score each by the greenness of the solvent system (indices 1 and 2 in the
        6-item list [catalyst, solvent1, solvent2, reagent1, reagent2, temperature]),
        and select the candidate with the lowest combined solvent penalty.

        Solvents are treated as a co-solvent system. Each solvent is scored on a
        0–3 penalty scale, and the two scores are combined additively:

            penalty = (s1_score + s2_score) / 6

        Individual solvent score mapping:
            0  no solvent (best)
            1  safe
            2  neutral (default for unknown)
            3  hazardous (worst)

        Combined penalty range: 0.0 (no solvents) → 1.0 (both hazardous).

        Selection rule:
            best candidate = argmin(penalty_0, ..., penalty_9)
            Ties are broken by model rank (first occurrence wins).

        Results are stored in:
            self.rxn_solvent_penalty     — penalty of the selected condition's solvent
            self.rxn_selected_condition  — full condition list of the selected candidate
        Must be called after load() and load_green_score().
        """
        if self.condition_recommender is None:
            self.load()

        self.rxn_solvent_penalty = {}
        self.rxn_selected_condition = {}
        self.rxn_condition_candidates = {}

        for rxn in tqdm(self.rxn_dict.keys(), desc="predicting conditions"):
            try:
                uncleaned_contexts = self.condition_recommender.get_n_conditions(
                    rxn, n=10, return_separate=True
                )
            except Exception as e:
                print(f"  [predict_conditions] warning: {e} — defaulting to neutral for {rxn[:60]}")
                uncleaned_contexts = []

            # Score each candidate as a co-solvent system: penalty = (s1 + s2) / 6
            # Hard override: any prohibited/highly hazardous solvent forces penalty = 1.0
            candidates = []  # list of (penalty, condition_set)
            for cond_set in (uncleaned_contexts or [])[:10]:
                s1_smi = cond_set[1] if len(cond_set) > 1 else ""
                s2_smi = cond_set[2] if len(cond_set) > 2 else ""
                if self._is_prohibited(s1_smi) or self._is_prohibited(s2_smi):
                    penalty = 1.0
                else:
                    penalty = (self._solvent_score(s1_smi) + self._solvent_score(s2_smi)) / 6
                candidates.append((penalty, cond_set))

            if candidates:
                # Pick the lowest penalty; ties broken by first occurrence (highest model rank)
                best_penalty, best_cond = min(candidates, key=lambda x: x[0])
            else:
                best_penalty = 2 / 3  # both solvents neutral — conservative fallback
                best_cond = []

            self.rxn_solvent_penalty[rxn] = best_penalty
            self.rxn_selected_condition[rxn] = best_cond

            # Store all candidates as (penalty, cond_set) in model-rank order
            self.rxn_condition_candidates[rxn] = candidates if candidates else [(2 / 3, [])]

    def calculate_atom_economy(self):
        """
        Calculate atom economy (AE) for each reaction in rxn_dict and store
        the penalty (1 − AE) in self.rxn_ae_penalty.

            AE(i) = MW(product) / Σ MW(reactants)    ∈ [0, 1]
            penalty(i) = 1 − AE(i)                   ∈ [0, 1]

        AE is computed from the reaction SMILES alone using
        molecular_weight_cached — no additional model is required.

        Why AE instead of PMI:
          - PMI is a route-level cumulative metric and requires solvent molar
            quantities, which the v1 condition recommender does not provide.
          - AE is a standard per-reaction green chemistry metric fully
            derivable from SMILES.

        Reactions where MW calculation fails default to penalty = 0.5 (neutral).
        AE values > 1 (possible when unlisted reagents contribute atoms) are
        clamped to 1 so that the penalty stays in [0, 1].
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

    def optimize_on_graph(self, weights=None, max_steps=5):
        """
        Run multi-objective optimization combining F1, F2, F3, F4, F5.

        Objective:
            minimize  Σ_i∈real  [ w1·(1−feasibility[i]) + w2 + w4·solvent_penalty[i] + w5·(1−AE[i]) ] * rb[i]
                    + Σ_s∈start  w3 * ppg[s] * rb[dummy(s)]

        Args:
            weights (list): [w1, w2, w3, w4, w5]
                w1 — weight for reaction feasibility       (F1)
                w2 — weight for reaction step count        (F2)
                w3 — weight for starting material cost     (F3, ppg)
                w4 — weight for solvent greenness penalty  (F4, Σsolvent_penalty/max_steps ∈ [0,1])
                w5 — weight for atom economy penalty       (F5, Σ(1−AE)/max_steps ∈ [0,1])
                Defaults to [0.2, 0.2, 0.2, 0.2, 0.2].
            max_steps (int): Maximum number of reaction steps (user-defined upper bound).
                F1 ∈ [0, max_steps] is divided by max_steps → [0, 1].
                F2 ∈ [1, max_steps] is divided by (max_steps − 1) → [0, 1].
                F3 route cost ∈ [ppg_min, n_sm_max·ppg_max] is mapped via
                (Σppg − ppg_min) / (n_sm_max·ppg_max − ppg_min) → [0, 1],
                where n_sm_max = max_steps − 2 (default 3 SMs for 5-step routes).
        """
        w1, w2, w3, w4, w5 = [float(w) for w in (weights or [0.2, 0.2, 0.2, 0.2, 0.2])]

        # Build encoded_rxn_dict from rxn_dict
        rxn_le = {}
        encoded_rxn_dict = {}
        for i, (key, value) in enumerate(self.rxn_dict.items()):
            rxn_le[i] = key
            encoded_rxn_dict[i] = dict(value)  # stoichiometry + feasibility
        num_rxns = len(encoded_rxn_dict)

        # Canonical target
        target_dict = {Chem.MolToSmiles(Chem.MolFromSmiles(self.target_list), True)}

        # Construct chemical dictionaries
        chem_dict_start = {}  # starting materials
        chem_dict_targ = {}   # target
        chem_dict_inter = {}  # intermediates
        chem_le = {}
        chem_le_rev = {}
        _id = 0
        for key, value in encoded_rxn_dict.items():
            for c, stoi in value.items():
                if c == "feasibility":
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
                elif c in target_dict:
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
            encoded_rxn_dict[_id] = {key: 1, "feasibility": 1.0}
            chem_dict_start[key][0].append(_id)
            start_cost[_id] = self.ppg_dict.get(key, 0.0)
            _id += 1
        real_edg  = range(dummy_edg_start)       # real synthesis steps
        dummy_edg = range(dummy_edg_start, _id)  # starting-material supply steps

        self.encoded_rxn_dict = encoded_rxn_dict

        # F3 normalization bounds — route-level cost mapped to [0, 1].
        #   min F3 = 1 SM  × ppg_min    (cheapest single starting material)
        #   max F3 = n_sm_max × ppg_max (most expensive, maximum number of SMs)
        # n_sm_max = max_steps − 2 (ASKCOS typically suggests 3 SMs for a 5-step route).
        # ppg_max is capped at the 95th percentile (nearest-rank) to prevent a single
        # exotic outlier from compressing the entire useful range toward zero.
        _ppg_vals = [v for v in self.ppg_dict.values() if v > 0.0]
        ppg_min   = min(_ppg_vals) if _ppg_vals else 0.0
        if _ppg_vals:
            _sorted   = sorted(_ppg_vals)
            _p95_rank = -(-len(_sorted) * 75 // 100)   # ceil(0.95 * n), integer-only
            ppg_max   = _sorted[min(_p95_rank - 1, len(_sorted) - 1)]
        else:
            ppg_max = 1.0
        # Clip ppg_dict and start_cost so every per-SM value ≤ ppg_max → F3 ∈ [0, 1]
        self.ppg_dict = {k: min(v, ppg_max) for k, v in self.ppg_dict.items()}
        start_cost    = {k: min(v, ppg_max) for k, v in start_cost.items()}
        n_sm_max  = max_steps - 2
        f3_range  = n_sm_max * ppg_max - ppg_min if n_sm_max * ppg_max != ppg_min else 1.0

        # Encode start / intermediate sets
        encoded_start_dict = {chem_le[k]: v for k, v in chem_dict_start.items()}
        inter_set = {chem_le[k] for k in chem_dict_inter}

        print("\n")
        print("number of starting materials: ", len(encoded_start_dict))
        print("number of intermediates:      ", len(inter_set))
        print("number of reactions:          ", num_rxns)
        print("weights — w1 (feasibility): {:.3f}  |  w2 (steps): {:.3f}  |  w3 (ppg): {:.3f}  |  w4 (solvent): {:.3f}  |  w5 (AE): {:.3f}".format(w1, w2, w3, w4, w5))
        print("\n")

        print("*************************************************")
        print("Performing process chemical synthesis planning...")
        print("*************************************************\n")

        # Build condition lookup from ALL candidate condition sets per reaction
        # (populated by predict_conditions; each entry is a list of up to 10
        # (penalty, cond_list) tuples — the LP will choose one per reaction)
        cond_le = {}      # int → condition chemical SMILES
        cond_le_rev = {}  # condition chemical SMILES → int
        _cid = 0
        for rxn_smiles, candidate_list in self.rxn_condition_candidates.items():
            for _penalty, cond_set in candidate_list:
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
            upBound=len(target_dict),
            cat="Continuous",
        )
        rb = LpVariable.dicts(
            "reaction",
            encoded_rxn_dict.keys(),
            cat="Binary",
        )
        # opti[i][j] = 1 iff reaction i is selected AND uses condition candidate j
        opti = {}
        for i in real_edg:
            n_opts = len(self.rxn_condition_candidates.get(rxn_le[i], [(0.5, [])]))
            opti[i] = LpVariable.dicts(
                "option" + str(i),
                range(n_opts),
                lowBound=0,
                upBound=1,
                cat="Binary",
            )

        prob = LpProblem("Network analysis", LpMinimize)

        # Per-reaction, per-option penalty lookup for F4
        # penalty_lookup[i][j] = solvent penalty for reaction i, condition option j
        penalty_lookup = {
            i: {
                j: self.rxn_condition_candidates.get(rxn_le[i], [(0.5, [])])[j][0]
                for j in range(len(self.rxn_condition_candidates.get(rxn_le[i], [(0.5, [])])))
            }
            for i in real_edg
        }

        # Combined objective
        #   F1 term: w1·(1−feasibility[i])/max_steps             — normalized to [0,1] (max_steps is upper bound)
        #   F2 term: w2/(max_steps−1)                            — normalized to [0,1] (min=1 step, max=max_steps)
        #   F4 term: (w4/max_steps)·Σ_j penalty[i][j]·opti[i][j] — normalized to [0,1] (min=0, max=max_steps)
        #   F5 term: w5·(1−AE[i])/max_steps                      — normalized to [0,1] (min=0, max=max_steps)
        # F1, F2, F5 act on rb[i]; F4 acts on opti[i][j] over real_edg.
        #   F3 term: w3·ppg[s]/f3_range                          — normalized to [0,1]; min=1·ppg_min, max=n_sm_max·ppg_max
        # F3 acts on rb[dummy(s)] over dummy_edg → separate lpSum.
        prob += (
            lpSum([
                (w1 * (1.0 - encoded_rxn_dict[i]["feasibility"]) / max_steps
                 + w2 / (max_steps - 1)
                 + w5 * self.rxn_ae_penalty.get(rxn_le[i], 0.5) / max_steps) * rb[i]
                + (w4 / max_steps) * lpSum([penalty_lookup[i][j] * opti[i][j] for j in penalty_lookup[i]])
                for i in real_edg
            ])
            + lpSum([w3 * start_cost[i] / f3_range * rb[i] for i in dummy_edg])
            - w2 / (max_steps - 1)         # F2 offset: completes (selected steps−1)/(max_steps−1) ∈ [0,1]
            - w3 * ppg_min / f3_range      # F3 offset: completes (Σppg−ppg_min)/(n_sm_max·ppg_max−ppg_min) ∈ [0,1]
        )

        # Flow constraints: exactly one pathway reaches a target
        for target in tqdm(chem_dict_targ, desc="target constraints"):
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
            prob += rb[key] >= r[key]
            prob += rb[key] <= r[key]

        # Option selection: exactly one condition option chosen per selected reaction
        # Σ_j opti[i][j] == rb[i]  (0 if reaction not selected, 1 if selected)
        for i in real_edg:
            prob += lpSum([opti[i][j] for j in penalty_lookup[i]]) == rb[i]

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
        selected_cond_option = {}  # rxn_id (int) → j (int), the chosen option index
        for v in prob.variables():
            print(v.name, "=", v.varValue)
            if v.name.startswith("reaction_") and v.varValue is not None and v.varValue > 0.5:
                rxn_no = int(v.name.split("_")[1])
                if rxn_no in real_edg:
                    selected_rxns_id_list.append(rxn_no)
                elif rxn_no in dummy_edg:
                    # dummy reaction is active → its starting material is used
                    smi = next(k for k in encoded_rxn_dict[rxn_no] if k != "feasibility")
                    used_start.add(smi)
            # Detect which condition option the LP chose: name format "option{i}_{j}"
            if v.name.startswith("option") and v.varValue is not None and v.varValue > 0.5:
                suffix = v.name[len("option"):]        # e.g. "3_1"
                i_str, j_str = suffix.rsplit("_", 1)
                rxn_no = int(i_str)
                if rxn_no in real_edg:
                    selected_cond_option[rxn_no] = int(j_str)

        used_inter = set()
        for rxn_id in selected_rxns_id_list:
            for chem in encoded_rxn_dict[rxn_id].keys():
                if chem == "feasibility":
                    continue
                if chem in chem_dict_inter or (
                    chem in chem_dict_targ and encoded_rxn_dict[rxn_id][chem] == -1
                ):
                    used_inter.add(chem)

        # Compute per-objective contributions for reporting
        f1_total = sum(1.0 - encoded_rxn_dict[i]["feasibility"] for i in selected_rxns_id_list) / max_steps
        f2_total = (len(selected_rxns_id_list) - 1) / (max_steps - 1)
        f3_total = (sum(self.ppg_dict.get(s, 0.0) for s in used_start) - ppg_min) / f3_range
        f4_total = sum(
            penalty_lookup[i].get(selected_cond_option.get(i, 0), 0.5)
            for i in selected_rxns_id_list
        ) / max_steps
        f5_total = sum(self.rxn_ae_penalty.get(rxn_le[i], 0.5) for i in selected_rxns_id_list) / max_steps

        print("number of selected reaction steps:  ", f2_total)
        print("number of starting materials:       ", len(used_start))
        print("number of intermediates:            ", len(used_inter))
        print("F1 (normalized feasibility penalties):  {:.4f}".format(f1_total))
        print("F2 (normalized step count):             {:.4f}".format(f2_total))
        print("F3 (normalized total ppg):              {:.4f}".format(f3_total))
        print("F4 (normalized solvent penalties):      {:.4f}".format(f4_total))
        print("F5 (normalized AE penalties):           {:.4f}".format(f5_total))
        print("weighted objective (w1*F1+w2*F2+w3*F3+w4*F4+w5*F5): {:.4f}".format(
            w1 * f1_total + w2 * f2_total + w3 * f3_total + w4 * f4_total + w5 * f5_total
        ))
        used_cond = set()
        for rxn_id in selected_rxns_id_list:
            j_chosen = selected_cond_option.get(rxn_id, 0)
            cands = self.rxn_condition_candidates.get(rxn_le[rxn_id], [(0.5, [])])
            if j_chosen < len(cands):
                _, cond_set = cands[j_chosen]
                used_cond.update(c for c in cond_set if c)

        # Topologically sort selected reactions (starting material → target order)
        selected_set = set(selected_rxns_id_list)
        deps = {rxn_id: set() for rxn_id in selected_rxns_id_list}
        for chem, (producers, consumers) in chem_dict_inter.items():
            sel_prod = [p for p in producers if p in selected_set]
            sel_cons = [c for c in consumers if c in selected_set]
            for p in sel_prod:
                for c in sel_cons:
                    deps[c].add(p)
        sorted_rxns = list(TopologicalSorter(deps).static_order())

        n_steps = len(sorted_rxns)
        print(f"\nSelected route ({n_steps} step{'s' if n_steps != 1 else ''}):")
        for step, rxn_id in enumerate(sorted_rxns, 1):
            feas = encoded_rxn_dict[rxn_id]["feasibility"]
            j_chosen = selected_cond_option.get(rxn_id, 0)
            cands = self.rxn_condition_candidates.get(rxn_le[rxn_id], [(0.5, [])])
            solv_penalty, chosen_cond = cands[j_chosen] if j_chosen < len(cands) else (0.5, [])
            ae = 1.0 - self.rxn_ae_penalty.get(rxn_le[rxn_id], 0.5)
            catalyst = chosen_cond[0] if len(chosen_cond) > 0 else ""
            solvent1 = chosen_cond[1] if len(chosen_cond) > 1 else ""
            solvent2 = chosen_cond[2] if len(chosen_cond) > 2 else ""
            reagent1 = chosen_cond[3] if len(chosen_cond) > 3 else ""
            reagent2 = chosen_cond[4] if len(chosen_cond) > 4 else ""
            temp     = chosen_cond[5] if len(chosen_cond) > 5 else ""
            print(f"  Step {step}/{n_steps}: {rxn_le[rxn_id]}")
            print(f"    feasibility={feas:.4f}  solvent_penalty={solv_penalty:.2f}"
                  f"  atom_economy={ae:.4f}  condition_option={j_chosen}")
            print(f"      catalyst={catalyst}  solvent1={solvent1}  solvent2={solvent2}"
                  f"  reagent1={reagent1}  reagent2={reagent2}  temp={temp}")
        print("\nSelected starting materials:")
        for smi in used_start:
            print(f"  ppg={self.ppg_dict.get(smi, 0.0):.2f}  {smi}")


def convert_network_json(data):
    """
    Convert network.json format to networkx node-link format expected by preprocess_graph.

    network.json uses:
      - data['dataGraph']['nodes'] and data['dataGraph']['edges']
      - edges have 'from'/'to' instead of 'source'/'target'
    """
    dg = data["dataGraph"]
    nodes = [dict(node) for node in dg["nodes"]]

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

    # target = "CN(C)CCOC(c1ccccc1)c1ccccc1"
    # target = "Cn1c(Cn2ccc(C(F)(F)F)c(Oc3cc(Cl)cc(C#N)c3)c2=O)n[nH]c1=O"
    target = "CC#CC(=O)N[C@H]1CCCN(c2c(F)cc(C(N)=O)c3[nH]c(C)c(C)c23)C1"

    with open(os.path.join("network2.json"), "r") as f:
        graph = convert_network_json(json.load(f))

    opt = ProcessChemOptimizer()
    opt.load_green_score(os.path.join("extended_solvent_list.csv"))    # must come before predict_conditions
    opt.load()                                                          # load condition recommender
    opt.preprocess_graph(target, graph)
    opt.predict_conditions()                                            # derive F4 solvent penalties
    opt.calculate_atom_economy()                                        # derive F5 AE penalties (no model needed)

    # Equal weighting across all five objectives
    opt.optimize_on_graph(weights=[0.2, 0.2, 0.2, 0.2, 0.2], max_steps=5)
