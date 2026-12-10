"""
Multi-objective optimizer combining:
  F1 — maximize reaction feasibility:       minimize Σ_i∈real  Σ_j (1−feasibility[i][j])    * opti[i][j]
  F2 — minimize reaction step count:        minimize Σ_i∈real  1                            * rb[i]
  F3 — minimize starting material cost:     minimize Σ_s∈start cost_mol[s]                  * rb[dummy(s)]
  F4 — minimize solvent greenness penalty:  minimize Σ_i∈real  Σ_j penalty[i][j]            * opti[i][j]
  F5 — maximize atom economy (AE):          minimize Σ_i∈real  (1−AE[i])                    * rb[i]

For F1, the top-10 condition sets are obtained from the neural-network context recommender for each reaction. Each
condition set is passed to the template-free WLN evaluator to obtain a per-condition feasibility score feasibility[
i][j].  The LP jointly selects both the path and the condition set via opti[i][j].

For F4, the same top-10 condition sets are scored for solvent greenness using the Penalty column of
extended_solvent_list.csv, so that minimizing the penalty favors greener solvents. Penalty from the ACS/GSK greenness
Score:

    score  →  penalty
       -   →    0.0   (no solvent predicted)
      +1   →    0.0   (preferred)
       0   →    1.0   (neutral; also used for solvents not in the list)
      −1   →    2.0   (avoid)
      −2   →    2.0   (highly hazardous; CSV Penalty 3 is capped at 2, see MAX_SOLVENT_PENALTY)

This version uses three solvent categories (0, 1, 2), so the CSV's fourth category (Penalty 3) is merged into 2.

For F5, atom economy (AE) is calculated purely from the reaction SMILES:
    AE(i) = MW(product) / Σ MW(reactants)   ∈ [0, 1]
    penalty(i) = 1 − AE(i)                  ∈ [0, 1]
No additional model is required.  Note that per-reaction AE is preferred over per-reaction PMI here because PMI is
inherently a route-level cumulative metric that requires molar quantities, whereas AE is a well-established per-step
green chemistry metric.

Combined objective (scalarized):
  minimize  Σ_i∈real  Σ_j  [ w1·(1−feasibility[i][j]) + w4·penalty[i][j] ] * opti[i][j]
          + Σ_i∈real  [ w2 + w5·(1−AE[i]) ] * rb[i]
          + Σ_s∈start  w3·cost_mol[s] * rb[dummy(s)]
  Tune w1/w2/w3/w4/w5 to balance the five terms.

Note on scaling:
  All objectives F1–F5 are normalized to [0, 1] via min-max normalization:
    f̂_i = (f_i − ideal_i) / (nadir_i − ideal_i)
  using reference points computed by compute_ideal_point() / compute_nadir_point().
"""
import csv
import os
import tempfile
from graphlib import TopologicalSorter
import networkx as nx
from pulp import LpVariable, LpProblem, LpMinimize, lpSum, value as lp_value
from rdkit import Chem
from tqdm import tqdm
import askcos.global_config as gc
from askcos.global_config import templatefree
from askcos.retrosynthetic.mcts.utils import prune, NODE_LINK_ATTRS
from askcos.utilities.contexts import clean_contexts
from askcos.utilities.descriptors import molecular_weight_cached
from runtime_profiler import RuntimeProfiler

# Set to e.g. pulp.PULP_CBC_CMD(msg=False) to silence CBC's per-solve log when
# benchmarking; None keeps PuLP's default solver and default verbosity.
SOLVER = None

_OUTLIER_SOLVENT_SMILES: frozenset = frozenset({"CN(C)C=O.CN(C)P(=O)(F)N(C)C"})


class ProcessChemOptimizer:
    # v1 uses three solvent categories (penalty 0, 1, 2); CSV Penalty 3 is merged into 2.
    MAX_SOLVENT_PENALTY = 2.0

    def __init__(self, condition_recommender=None):
        """Initialize"""
        self.condition_recommender = condition_recommender
        self.graph = None
        self.rxn_dict = None                # reactions dictionary
        self.target_list = None             # target list
        self.start_set = None               # starting materials set
        self.ppg_dict = None                # purchase price per gram ($/g) for starting materials
        self.cost_mol_dict = None           # purchase cost per mole ($/mol) for starting materials
        self.solvent_penalty_dict = {}      # solvent SMILES → F4 penalty (Penalty column of the solvent CSV)
        self.rxn_ae_penalty = {}            # reaction SMILES → F5 atom economy penalty in [0, 1]
        self.rxn_condition_candidates = {}  # reaction SMILES → [(penalty, cond_set, feasibility), ...] all candidates
        self.evaluator = None
        self.ideal_point = None             # {1: float, ..., 5: float} — set by compute_ideal_point()
        self.nadir_point = None             # {1: float, ..., 5: float} — set by compute_nadir_point()
        self.profiler = RuntimeProfiler()   # end-to-end wall/CPU accounting

    def load(self):
        """
        Load the neural-network context recommender model and WNL evaluator.
        """
        if self.condition_recommender is None:
            with self.profiler.stage("model_load_context_recommender"):
                from askcos.synthetic.context.neuralnetwork import NeuralNetContextRecommender
                self.condition_recommender = NeuralNetContextRecommender()
                self.condition_recommender.load_nn_model(
                    model_path=gc.NEURALNET_CONTEXT_REC["model_path"],
                    info_path=gc.NEURALNET_CONTEXT_REC["info_path"],
                    weights_path=gc.NEURALNET_CONTEXT_REC["weights_path"],
                )

        if self.evaluator is None:
            with self.profiler.stage("model_load_wln_evaluator"):
                from askcos.synthetic.evaluation.evaluator import Evaluator
                self.evaluator = Evaluator()

    def preprocess_graph(self, target, graph):
        """
        Preprocess the tree builder graph to extract necessary data from it.

        Args:
            target (str): target molecule SMILES
            graph (dict): tree builder reaction network in node-link format
        """
        _t = self.profiler.start()
        nx_graph = nx.node_link_graph(graph, directed=True, multigraph=False, attrs=NODE_LINK_ATTRS)
        mol = Chem.MolFromSmiles(target)
        canonical_target = Chem.MolToSmiles(mol) if mol else target
        nx_graph = prune(nx_graph, root=canonical_target)

        self.graph = nx.node_link_data(nx_graph)
        self.rxn_dict = {}
        self.start_set = set()
        self.ppg_dict = {}
        self.cost_mol_dict = {}

        for node in tqdm(self.graph["nodes"], desc="preprocessing pruned graph"):
            if node["type"] == "reaction":
                rxn = node["id"]
                if rxn not in self.rxn_dict:
                    self.rxn_dict[rxn] = {}
                rcts = rxn.split(">>")[0]
                prd = rxn.split(">>")[1]
                for rct in rcts.split("."):
                    mol = Chem.MolFromSmiles(rct)
                    canon_rct = Chem.MolToSmiles(mol, True) if mol else rct
                    self.rxn_dict[rxn][canon_rct] = -1
                mol = Chem.MolFromSmiles(prd)
                canon_prd = Chem.MolToSmiles(mol, True) if mol else prd
                self.rxn_dict[rxn][canon_prd] = 1
                # feasibility evaluated per condition in predict_and_evaluate_conditions()
                self.rxn_dict[rxn]["feasibility"] = 0.0

            elif node["type"] == "chemical" and node["terminal"]:
                mol = Chem.MolFromSmiles(node["id"])
                canon_id = Chem.MolToSmiles(mol, True) if mol else node["id"]
                self.start_set.add(canon_id)
                ppg = node.get("ppg", 0.0) or 0.0
                mw = molecular_weight_cached(canon_id)
                self.cost_mol_dict[canon_id] = ppg * mw if mw else 0.0
                self.ppg_dict[canon_id] = ppg

        self.target_list = target
        self.profiler.stop("graph_preprocessing", _t)
        self.profiler.set_size(
            pruned_nodes=len(self.graph["nodes"]),
            reaction_nodes=len(self.rxn_dict),
            terminal_chemicals=len(self.start_set),
        )

    def load_green_score(self, csv_path):
        """
        Load a greenness/desirability score table from a CSV file.

        Expected columns: Name, CAS, SMILES, Score, Penalty, Source
        (as written by combine_solvent_lists.py). Only SMILES and Penalty are used here.

        Penalty is the F4 penalty for the solvent: 0 preferred, 1 neutral, 2 avoid,
        3 highly hazardous with the default mapping in combine_solvent_lists.py.
        Penalties above MAX_SOLVENT_PENALTY are capped at it on load, so 3 becomes 2.

        SMILES are re-canonicalized via RDKit on load so lookups are robust to formatting differences.  Rows whose
        SMILES cannot be parsed are skipped with a warning.

        Args:
            csv_path (str): path to the CSV file (e.g. "extended_solvent_list.csv")
        """
        self.solvent_penalty_dict = {}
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
                self.solvent_penalty_dict[canonical] = min(float(row["Penalty"]), self.MAX_SOLVENT_PENALTY)
        print(f"Loaded {len(self.solvent_penalty_dict)} solvent penalties "
              f"from '{csv_path}' ({skipped} rows skipped).")

    def _solvent_score(self, smi):
        """Return the F4 penalty for a solvent SMILES, read from the CSV's Penalty column.

        0.0 if no solvent was predicted; 1.0 (neutral) if the solvent is not in the list.
        """
        if not smi:
            return 0.0  # no solvent predicted
        mol = Chem.MolFromSmiles(smi)
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True) if mol else smi
        return self.solvent_penalty_dict.get(canonical, 1.0)  # unlisted -> neutral

    def predict_and_evaluate_conditions(self):
        """
        For each reaction in rxn_dict, query the top-10 recommended condition sets, evaluate each set, and score each
        by the greenness of the solvent system (indices 1 and 2 in the 6-item list [catalyst1, solvent1, solvent2,
        reagent1, reagent2, temperature]).

            penalty = s_1 + s_2

        Combined penalty range: 0.0 (both best) → 4.0 (both hazardous)
        """
        if self.condition_recommender is None:
               self.load()
        if self.evaluator is None:
            from askcos.synthetic.evaluation.evaluator import Evaluator
            self.evaluator = Evaluator()

        self.rxn_condition_candidates = {}

        for rxn in tqdm(self.rxn_dict.keys(), desc="predicting and evaluating conditions"):
            rcts = rxn.split(">>")[0]
            prd = rxn.split(">>")[1]
            _t = self.profiler.start()
            try:
                uncleaned_contexts = self.condition_recommender.get_n_conditions(
                    rxn, n=10, return_separate=True
                )
            except Exception as e:
                print(f"  [predict_and_evaluate_conditions] warning: {e} — defaulting to neutral for {rxn[:60]}")
                uncleaned_contexts = []
            self.profiler.stop("context_recommendation", _t, sample=True)

            # Evaluate feasibility for each condition set using WLN
            _t = self.profiler.start()
            if uncleaned_contexts:
                try:
                    contexts = self.condition_recommender.postprocess(uncleaned_contexts)
                    contexts = clean_contexts(contexts)
                    eval_res = self.evaluator.evaluate(rcts, prd, contexts, forward_scorer=templatefree)
                    feasibility_scores = [res["target"]["prob"] for res in eval_res]
                except Exception:
                    feasibility_scores = [0.0] * len(uncleaned_contexts)
            else:
                feasibility_scores = []
            self.profiler.stop("wln_forward_evaluation", _t, sample=True)

            # Score each candidate: score each solvent slot as a unit, combine: s1 + s2
            candidates = []  # list of (penalty, condition_set, feasibility)
            for idx, cond_set in enumerate((uncleaned_contexts or [])[:10]):
                s1_smi = cond_set[1] if len(cond_set) > 1 else ""
                s2_smi = cond_set[2] if len(cond_set) > 2 else ""
                if s1_smi in _OUTLIER_SOLVENT_SMILES or s2_smi in _OUTLIER_SOLVENT_SMILES:
                    feasibility = 0.0
                else:
                    feasibility = feasibility_scores[idx] if idx < len(feasibility_scores) else 0.0
                s1_worst = self._solvent_score(s1_smi)
                s2_worst = self._solvent_score(s2_smi)
                penalty = s1_worst + s2_worst
                candidates.append((penalty, cond_set, feasibility))

            # Store all candidates as (penalty, cond_set, feasibility) in model-rank order
            self.rxn_condition_candidates[rxn] = candidates if candidates else [(2.0, [], 0.0)]

    def calculate_atom_economy(self):
        """
        Calculate atom economy (AE) for each reaction in rxn_dict and store the penalty (1 − AE) in self.rxn_ae_penalty.

            AE(i) = MW(product) / Σ MW(reactants)    ∈ [0, 1]
            penalty(i) = 1 − AE(i)                   ∈ [0, 1]

        AE is computed from the reaction SMILES alone using molecular_weight_cached — no additional model is required.

        Reactions where MW calculation fails default to penalty = 0.5 (neutral).
        AE values > 1 (possible when unlisted reagents contribute atoms) are clamped to 1 so that the penalty stays
        in [0, 1].
        """
        _t = self.profiler.start()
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
        self.profiler.stop("atom_economy", _t)
        print(f"Atom economy penalties computed for {len(self.rxn_ae_penalty)} reactions.")

    def _build_lp_components(self):
        """
        Build all LP components shared across single-objective and multi-objective solves.

        Encodes reactions and chemicals, creates dummy supply edges, creates LP variables (r, rb, opti),
        builds solv_penalty_lookup and feasibility_lookup, and returns a closure add_constraints_fn(prob) that
        attaches all five constraint groups to any LpProblem.

        Returns:
            tuple of (r, rb, opti, real_edg, dummy_edg,
                      solv_penalty_lookup, feasibility_lookup, start_cost,
                      rxn_le, encoded_rxn_dict,
                      chem_dict_targ, chem_dict_inter, chem_dict_start,
                      add_constraints_fn)
        """
        _t = self.profiler.start()
        # Build encoded_rxn_dict from rxn_dict
        rxn_le = {}
        encoded_rxn_dict = {}
        for i, (key, value) in enumerate(self.rxn_dict.items()):
            rxn_le[i] = key
            encoded_rxn_dict[i] = dict(value)  # stoichiometry + feasibility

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

        # Create dummy reactions (one per starting material) and record cost.
        # rb[dummy_id] = 1 iff the starting material is consumed in the selected pathway.
        dummy_edg_start = len(encoded_rxn_dict)
        _id = dummy_edg_start
        start_cost = {}   # dummy_id → $/mol cost of its starting material
        for key in chem_dict_start.keys():
            encoded_rxn_dict[_id] = {key: 1, "feasibility": 1.0}
            chem_dict_start[key][0].append(_id)
            start_cost[_id] = self.cost_mol_dict.get(key, 0.0)
            _id += 1
        real_edg  = range(dummy_edg_start)       # real synthesis steps
        dummy_edg = range(dummy_edg_start, _id)  # starting-material supply steps

        # Build condition lookup from ALL candidate condition sets per reaction
        # populated by predict_and_evaluate_conditions; each entry is a list of up to 10
        # (penalty, cond_set, feasibility) tuples — the LP will choose one per reaction
        cond_le = {}      # int → condition chemical SMILES
        cond_le_rev = {}  # condition chemical SMILES → int
        _cid = 0
        for rxn_smiles, candidate_list in self.rxn_condition_candidates.items():
            for _penalty, cond_set, _feasibility in candidate_list:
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

        # Per-reaction, per-option penalty lookup for F4
        # solv_penalty_lookup[i][j] = solvent penalty for reaction i, condition option j
        solv_penalty_lookup = {
            i: {
                j: self.rxn_condition_candidates.get(rxn_le[i], [(2.0, [], 0.0)])[j][0]
                for j in range(len(self.rxn_condition_candidates.get(rxn_le[i], [(2.0, [], 0.0)])))
            }
            for i in real_edg
        }
        # Per-reaction, per-option feasibility lookup for F1
        # feasibility_lookup[i][j] = WLN feasibility for reaction i evaluated with condition option j
        feasibility_lookup = {
            i: {
                j: self.rxn_condition_candidates.get(rxn_le[i], [(2.0, [], 0.0)])[j][2]
                for j in range(len(self.rxn_condition_candidates.get(rxn_le[i], [(2.0, [], 0.0)])))
            }
            for i in real_edg
        }

        def add_constraints_fn(prob):
            # Target flow constraints: exactly one pathway reaches a target
            for target in chem_dict_targ:
                rxn_to_target = [
                    k for k, v in encoded_rxn_dict.items() if target in v and v[target] == 1
                ]
                rxn_from_target = [
                    k for k, v in encoded_rxn_dict.items() if target in v and v[target] == -1
                ]
                prob += lpSum([r[i] for i in rxn_to_target]) == 1 + lpSum([r[i] for i in rxn_from_target])

            # Intermediate flow conservation: flow in == flow out
            for inter, related_rxns in chem_dict_inter.items():
                prob += lpSum([r[i] for i in related_rxns[0]]) == lpSum([r[j] for j in related_rxns[1]])

            # Starting material flow conservation
            for start, related_rxns in chem_dict_start.items():
                prob += lpSum([r[i] for i in related_rxns[0]]) == lpSum([r[i] for i in related_rxns[1]])

            # Reaction selection: rb[i] = 1 iff r[i] > 0
            for key in encoded_rxn_dict.keys():
                prob += rb[key] >= r[key]
                prob += rb[key] <= r[key]

            # Option selection: exactly one condition option chosen per selected reaction
            # Σ_j opti[i][j] == rb[i]  (0 if reaction not selected, 1 if selected)
            for i in real_edg:
                prob += lpSum([opti[i][j] for j in solv_penalty_lookup[i]]) == rb[i]

            # Feasibility elimination: a condition option with zero feasibility cannot be selected
            for i in real_edg:
                for j, feas in feasibility_lookup[i].items():
                    if feas == 0.0:
                        prob += opti[i][j] <= 0

        self.profiler.stop("lp_variable_setup", _t)
        return (
            r, rb, opti, real_edg, dummy_edg,
            solv_penalty_lookup, feasibility_lookup, start_cost,
            rxn_le, encoded_rxn_dict,
            chem_dict_targ, chem_dict_inter, chem_dict_start,
            add_constraints_fn,
        )

    def compute_ideal_point(self) -> dict:
        """
        Compute the ideal point by independently minimizing each of F1–F5.

        Solves 5 single-objective LpMinimize problems, one per objective.  The resulting raw optimal values form the
        lower reference bounds used for min-max normalization:
            f̂_i = (f_i − ideal_i) / (nadir_i − ideal_i)

        Returns:
            dict: {1: f1_min, 2: f2_min, 3: f3_min, 4: f4_min, 5: f5_min}
                  Raw (un-normalized) best-case values for each objective.
        """
        (r, rb, opti, real_edg, dummy_edg,
         solv_penalty_lookup, feasibility_lookup, start_cost,
         rxn_le, encoded_rxn_dict,
         chem_dict_targ, chem_dict_inter, chem_dict_start,
         add_constraints_fn) = self._build_lp_components()

        f1_expr = lpSum([
            lpSum([(1.0 - feasibility_lookup[i][j]) * opti[i][j] for j in feasibility_lookup[i]])
            for i in real_edg
        ])
        f2_expr = lpSum([rb[i] for i in real_edg])
        f3_expr = lpSum([start_cost[i] * rb[i] for i in dummy_edg])
        f4_expr = lpSum([
            lpSum([solv_penalty_lookup[i][j] * opti[i][j] for j in solv_penalty_lookup[i]])
            for i in real_edg
        ])
        f5_expr = lpSum([self.rxn_ae_penalty.get(rxn_le[i], 0.5) * rb[i] for i in real_edg])

        exprs = {1: f1_expr, 2: f2_expr, 3: f3_expr, 4: f4_expr, 5: f5_expr}
        ideal = {}

        print("\nComputing ideal point (5 single-objective minimization)...\n")
        for idx, expr in exprs.items():
            _t = self.profiler.start()
            prob = LpProblem(f"F{idx}_min", LpMinimize)
            prob += expr
            add_constraints_fn(prob)
            _build_wall = self.profiler.start()[0] - _t[0]
            self.profiler.stop("milp_model_assembly", _t)
            with tempfile.TemporaryDirectory() as tmpdir:
                prob.writeLP(os.path.join(tmpdir, f"f{idx}_min.lp"))
                prob.solve(SOLVER)
            self.profiler.record_solve(f"F{idx}_min", prob, build_wall=_build_wall)
            raw_val = lp_value(prob.objective)
            if raw_val is None:
                raise RuntimeError(
                    f"F{idx} single-objective minimization LP is infeasible. "
                    "Check graph connectivity."
                )
            ideal[idx] = raw_val
            print(f"  F{idx} ideal (min) = {raw_val:.6f}\n")

        self.ideal_point = ideal
        return ideal

    def compute_nadir_point(self) -> dict:
        """
        Compute the nadir point by independently maximizing each of F1–F5.

        Solves 5 single-objective problems (minimize −F_i, equivalent to maximizing F_i), one per objective.  The
        resulting raw worst-case values form the upper reference bounds for min-max normalization:
            f̂_i = (f_i − ideal_i) / (nadir_i − ideal_i)

        Returns:
            dict: {1: f1_max, 2: f2_max, 3: f3_max, 4: f4_max, 5: f5_max}
                  Raw (un-normalized) worst-case values for each objective.
        """
        (r, rb, opti, real_edg, dummy_edg,
         solv_penalty_lookup, feasibility_lookup, start_cost,
         rxn_le, encoded_rxn_dict,
         chem_dict_targ, chem_dict_inter, chem_dict_start,
         add_constraints_fn) = self._build_lp_components()

        f1_expr = lpSum([
            lpSum([(1.0 - feasibility_lookup[i][j]) * opti[i][j] for j in feasibility_lookup[i]])
            for i in real_edg
        ])
        f2_expr = lpSum([rb[i] for i in real_edg])
        f3_expr = lpSum([start_cost[i] * rb[i] for i in dummy_edg])
        f4_expr = lpSum([
            lpSum([solv_penalty_lookup[i][j] * opti[i][j] for j in solv_penalty_lookup[i]])
            for i in real_edg
        ])
        f5_expr = lpSum([self.rxn_ae_penalty.get(rxn_le[i], 0.5) * rb[i] for i in real_edg])

        exprs = {1: f1_expr, 2: f2_expr, 3: f3_expr, 4: f4_expr, 5: f5_expr}
        nadir = {}

        print("Computing nadir point (5 single-objective maximization)...\n")
        for idx, expr in exprs.items():
            _t = self.profiler.start()
            prob = LpProblem(f"F{idx}_max", LpMinimize)
            prob += -1 * expr   # minimize −F_i ≡ maximize F_i
            add_constraints_fn(prob)
            _build_wall = self.profiler.start()[0] - _t[0]
            self.profiler.stop("milp_model_assembly", _t)
            with tempfile.TemporaryDirectory() as tmpdir:
                prob.writeLP(os.path.join(tmpdir, f"f{idx}_max.lp"))
                prob.solve(SOLVER)
            self.profiler.record_solve(f"F{idx}_max", prob, build_wall=_build_wall)
            raw_val = lp_value(prob.objective)
            if raw_val is None:
                raise RuntimeError(
                    f"F{idx} single-objective maximization LP is infeasible. "
                    "Check graph connectivity."
                )
            nadir[idx] = -raw_val   # negate back to recover max F_i value
            print(f"  F{idx} nadir  (max) = {nadir[idx]:.6f}\n")

        self.nadir_point = nadir
        return nadir

    def optimize_on_graph(self, weights: object = None) -> dict:
        """
        Run multi-objective optimization combining F1, F2, F3, F4, F5.

        Uses min-max normalization with reference points computed by compute_ideal_point() / compute_nadir_point():
            f̂_i = (f_i − ideal_i) / (nadir_i − ideal_i)

        Args:
            weights (list): [w1, w2, w3, w4, w5]
                w1 — weight for reaction feasibility penalty    (F1)
                w2 — weight for reaction step count             (F2)
                w3 — weight for starting material cost          (F3)
                w4 — weight for solvent greenness penalty       (F4)
                w5 — weight for atom economy penalty            (F5)
                Defaults to [0.2, 0.2, 0.2, 0.2, 0.2].

        Returns:
            dict: the weights, the raw values f1_raw … f5_raw, the normalized values f1_total … f5_total,
            the weighted objective, and three route-level quantities for reporting and plotting:
                f1_route_feas — product of the chosen per-step WLN feasibilities
                f3_raw_g      — total starting-material cost in $/g
                f5_route_ae   — route atom economy, MW(target) / Σ MW(starting materials), capped at 1
        """
        w1, w2, w3, w4, w5 = [float(w) for w in (weights or [0.2, 0.2, 0.2, 0.2, 0.2])]

        (r, rb, opti, real_edg, dummy_edg, solv_penalty_lookup, feasibility_lookup, start_cost,
         rxn_le, encoded_rxn_dict,
         chem_dict_targ, chem_dict_inter, chem_dict_start,
         add_constraints_fn) = self._build_lp_components()

        print("Performing process chemical synthesis planning...")

        f1_expr = lpSum([
            lpSum([(1.0 - feasibility_lookup[i][j]) * opti[i][j] for j in feasibility_lookup[i]])
            for i in real_edg
        ])
        f2_expr = lpSum([rb[i] for i in real_edg])
        f3_expr = lpSum([start_cost[i] * rb[i] for i in dummy_edg])
        f4_expr = lpSum([
            lpSum([solv_penalty_lookup[i][j] * opti[i][j] for j in solv_penalty_lookup[i]])
            for i in real_edg
        ])
        f5_expr = lpSum([self.rxn_ae_penalty.get(rxn_le[i], 0.5) * rb[i] for i in real_edg])

        # Min-max normalization: (Fi − ideal_i) / max(nadir_i − ideal_i, ε)
        # Ideal-point offset terms are included so the objective value is in [0, 1].  They are constant and do not
        # affect optimal solution.
        def _scale(i):
            return 1.0 / max(self.nadir_point[i] - self.ideal_point[i], 1e-8)

        objective = (
            w1 * _scale(1) * f1_expr
            + w2 * _scale(2) * f2_expr
            + w3 * _scale(3) * f3_expr
            + w4 * _scale(4) * f4_expr
            + w5 * _scale(5) * f5_expr
            - w1 * _scale(1) * self.ideal_point[1]   # F1 offset
            - w2 * _scale(2) * self.ideal_point[2]   # F2 offset
            - w3 * _scale(3) * self.ideal_point[3]   # F3 offset
            - w4 * _scale(4) * self.ideal_point[4]   # F4 offset
            - w5 * _scale(5) * self.ideal_point[5]   # F5 offset
        )

        _t = self.profiler.start()
        prob = LpProblem("RouteDesign", LpMinimize)
        prob += objective
        add_constraints_fn(prob)
        _build_wall = self.profiler.start()[0] - _t[0]
        self.profiler.stop("milp_model_assembly", _t)

        print("Optimization problem set up. Solving...")

        with tempfile.TemporaryDirectory() as tmpdir:
            prob.writeLP(os.path.join(tmpdir, "askcos_optimization_prob.lp"))
            prob.solve(SOLVER)
        self.profiler.record_solve(
            f"scalarized_w={list(weights) if weights is not None else 'default'}",
            prob, build_wall=_build_wall,
        )

        selected_rxns_id_list = []
        used_start = set()
        selected_cond_option = {}  # rxn_id (int) → j (int), the chosen option index
        for v in prob.variables():
            # print(v.name, "=", v.varValue)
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

        # Compute raw per-objective values from the selected route
        f1_raw = sum(
            1.0 - feasibility_lookup[i].get(selected_cond_option.get(i, 0), 0.0)
            for i in selected_rxns_id_list
        )
        f2_raw = float(len(selected_rxns_id_list))
        f3_raw = sum(self.cost_mol_dict.get(s, 0.0) for s in used_start)
        f4_raw = sum(
            solv_penalty_lookup[i].get(selected_cond_option.get(i, 0), 2.0)
            for i in selected_rxns_id_list
        )
        f5_raw = sum(self.rxn_ae_penalty.get(rxn_le[i], 0.5) for i in selected_rxns_id_list)

        # Route-level quantities for reporting (not used by the MILP)
        f1_route_feas = 1.0
        for i in selected_rxns_id_list:
            f1_route_feas *= feasibility_lookup[i].get(selected_cond_option.get(i, 0), 0.0)
        f3_raw_g = sum(self.ppg_dict.get(s, 0.0) for s in used_start)
        _mw_sm_sum = sum(molecular_weight_cached(s) for s in used_start)
        f5_route_ae = (min(molecular_weight_cached(self.target_list) / _mw_sm_sum, 1.0)
                       if _mw_sm_sum > 0 else 0.0)

        # Normalize to [0, 1] for reporting (min-max normalization)
        def _norm(i, raw):
            return (raw - self.ideal_point[i]) / max(
                self.nadir_point[i] - self.ideal_point[i], 1e-8
            )
        f1_total = _norm(1, f1_raw)
        f2_total = _norm(2, f2_raw)
        f3_total = _norm(3, f3_raw)
        f4_total = _norm(4, f4_raw)
        f5_total = _norm(5, f5_raw)
        print("F1 (normalized feasibility penalties):  {:.4f}".format(f1_total))
        print("F2 (normalized step count):             {:.4f}".format(f2_total))
        print("F3 (normalized total SM cost):          {:.4f}".format(f3_total))
        print("F4 (normalized solvent penalties):      {:.4f}".format(f4_total))
        print("F5 (normalized AE penalties):           {:.4f}".format(f5_total))
        print("weighted objective (w1*F1+w2*F2+w3*F3+w4*F4+w5*F5): {:.4f}".format(
            w1 * f1_total + w2 * f2_total + w3 * f3_total + w4 * f4_total + w5 * f5_total
        ))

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
            j_chosen = selected_cond_option.get(rxn_id, 0)
            cands = self.rxn_condition_candidates.get(rxn_le[rxn_id], [(2.0, [], 0.0)])
            solv_penalty, chosen_cond, feas = cands[j_chosen] if j_chosen < len(cands) else (2.0, [], 0.0)
            ae = 1.0 - self.rxn_ae_penalty.get(rxn_le[rxn_id], 0.5)
            catalyst = chosen_cond[0] if len(chosen_cond) > 0 else ""
            solvent1 = chosen_cond[1] if len(chosen_cond) > 1 else ""
            solvent2 = chosen_cond[2] if len(chosen_cond) > 2 else ""
            reagent1 = chosen_cond[3] if len(chosen_cond) > 3 else ""
            reagent2 = chosen_cond[4] if len(chosen_cond) > 4 else ""
            temp     = chosen_cond[5] if len(chosen_cond) > 5 else ""
            print(f"\nStep {step}/{n_steps}: {rxn_le[rxn_id]}")
            print(f"feasibility: {feas:.4f}")
            print(f"solvent penalty: {solv_penalty:.1f}")
            print(f"atom economy: {ae:.4f}")
            print(f"condition option: {j_chosen}")
            print(f"catalyst: {catalyst}")
            print(f"solvent1: {solvent1}")
            print(f"solvent2: {solvent2}")
            print(f"reagent1: {reagent1}")
            print(f"reagent2: {reagent2}")
            print(f"temp: {temp}")
        print("\nSelected starting materials:")
        for smi in used_start:
            print(f"${self.ppg_dict.get(smi, 0.0):.0f}/g  {smi}")

        return {
            "weights": [w1, w2, w3, w4, w5],
            "f1_raw": f1_raw,
            "f1_route_feas": f1_route_feas,
            "f2_raw": f2_raw,
            "f3_raw": f3_raw,
            "f3_raw_g": f3_raw_g,
            "f4_raw": f4_raw,
            "f5_raw": f5_raw,
            "f5_route_ae": f5_route_ae,
            "f1_total": f1_total,
            "f2_total": f2_total,
            "f3_total": f3_total,
            "f4_total": f4_total,
            "f5_total": f5_total,
            "weighted_obj": w1*f1_total + w2*f2_total + w3*f3_total + w4*f4_total + w5*f5_total,
        }


if __name__ == "__main__":
    import json

    network_file = os.path.join("examples", "network_doravirine.json")
    with open(os.path.join(network_file), "r") as f:
        network_data = json.load(f)

    target = network_data["dispGraph"]["nodes"][0]["smiles"]

    opt = ProcessChemOptimizer()
    opt.profiler.label = os.path.basename(network_file).replace("network_", "").replace(".json", "")
    opt.load_green_score(os.path.join("extended_solvent_list.csv"))
    opt.load()
    opt.preprocess_graph(target, network_data["dataGraph"])
    opt.predict_and_evaluate_conditions()
    opt.calculate_atom_economy()

    # Compute ideal and nadir reference points (10 MILP solves, one-time cost)
    opt.compute_ideal_point()
    opt.compute_nadir_point()

    # Sweep over weight combinations
    weight_configs = [
        [0.200, 0.200, 0.200, 0.200, 0.200],
        [0.900, 0.025, 0.025, 0.025, 0.025],
        [0.025, 0.900, 0.025, 0.025, 0.025],
        [0.025, 0.025, 0.900, 0.025, 0.025],
        [0.025, 0.025, 0.025, 0.900, 0.025],
        [0.025, 0.025, 0.025, 0.025, 0.900],
        # add more as needed
    ]

    for w in weight_configs:
        print(f"\n=== weights: {w} ===\n")
        opt.optimize_on_graph(weights=w)

    # End-to-end runtime accounting (reviewer request: tractability evidence)
    opt.profiler.set_size(weight_configs=len(weight_configs))
    opt.profiler.print_report()
    opt.profiler.to_json("runtime_" + opt.profiler.label + ".json")
