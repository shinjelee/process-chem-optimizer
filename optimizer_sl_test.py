"""
Reaction Graph Optimizer that takes in a tree builder graph, predict
conditions and evaluate reactions, and find the optimal pathway(s)

Key functions:
- preprocess the graph
- predict conditions and evaluate reactions
- run optimization
"""
import collections
import os
import tempfile
import json

import networkx as nx
from pulp import LpVariable, LpProblem, LpMinimize, lpSum
from rdkit import Chem
from tqdm import tqdm

import askcos.global_config as gc
from askcos.retrosynthetic.mcts.utils import prune
from askcos.utilities.contexts import clean_contexts
from askcos.utilities.io.logger import MyLogger

MyLogger.initialize_logFile()


class ReactionGraphOptimizer:
    def __init__(self, condition_recommender=None, evaluator=None, scscorer=None, **kwargs):
        self.condition_recommender = condition_recommender
        self.evaluator = evaluator
        self.scscorer = scscorer        # synthetic complexity score 1-5

        self.graph = None
        self.rxn_dict = None            # reactions dictionary
        self.target_list = None         # targets list
        self.start_set = None           # starting materials set
        self.encoded_rxn_dict = None    # encoded reactions dictionary
        self.cond_dict = None           # reaction conditions dictionary

    def load(self):
        """Load necessary models"""
        if self.condition_recommender is None:
            # use the version that returns conditions separately (V1)
            # need to update V1 -> V2
            from askcos.synthetic.context.neuralnetwork import NeuralNetContextRecommender
            self.condition_recommender = NeuralNetContextRecommender()
            self.condition_recommender.load_nn_model(
                model_path=gc.NEURALNET_CONTEXT_REC["model_path"],
                info_path=gc.NEURALNET_CONTEXT_REC["info_path"],
                weights_path=gc.NEURALNET_CONTEXT_REC["weights_path"],
            )

        if self.evaluator is None:
            from askcos.synthetic.evaluation.evaluator import Evaluator
            self.evaluator = Evaluator()

        if self.scscorer is None:
            from askcos.prioritization.precursors.scscore import SCScorePrecursorPrioritizer
            self.scscorer = SCScorePrecursorPrioritizer()
            self.scscorer.load_model(model_tag="1024bool")

    def preprocess_graph(self, targets, graph):
        """
        Extract necessary data from the tree builder graph

        Args:
            targets (list): list of target molecule SMILES
            graph (dict): tree builder reaction network in node-link format
        """
        # Prune graph first to remove all non-terminal chemical nodes
        nx_graph = nx.node_link_graph(graph)
        nx_graph = prune(nx_graph, root=targets[0])

        self.graph = nx.node_link_data(nx_graph)
        self.rxn_dict = {}
        self.target_list = {}
        self.start_set = set()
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
            elif node["type"] == "chemical" and node["terminal"]:
                self.start_set.add(node["id"])
        self.target_list = targets

    def predict_conditions_and_evaluate(self):
        """
        Predict reaction conditions for all reactions and evaluate them
        """
        if self.condition_recommender is None or self.evaluator is None:
            self.load()

        # Label rxns
        i = 0
        rxn_le = {}
        encoded_rxn_dict = {}
        for key, value in self.rxn_dict.items():
            rxn_le[i] = key
            encoded_rxn_dict[i] = value
            i += 1

        cond_dict = collections.defaultdict(list)
        for key, value in tqdm(encoded_rxn_dict.items()):
            rxn = rxn_le[key]
            rsmi = rxn.split(">>")[0]  # reactant SMILES
            psmi = rxn.split(">>")[1]  # product SMILES
            uncleaned_contexts = self.condition_recommender.get_n_conditions(
                rxn, n=3, return_separate=True
            )  # 10 conditions (contexts)
            contexts = self.condition_recommender.postprocess(uncleaned_contexts)
            contexts = clean_contexts(contexts)  # Prepare for evaluator
            try:
                eval_res = self.evaluator.evaluate(rsmi, psmi, contexts)
            except Exception as e:
                print(e)
                eval_res = [{"target": {"prob": 0}}] * len(uncleaned_contexts)
            encoded_rxn_dict[key]["cond"] = {}
            encoded_rxn_dict[key]["score"] = {}
            for i in range(len(eval_res)):
                eval_res[i]["context"] = uncleaned_contexts[i][:5]
                encoded_rxn_dict[key]["cond"][i] = eval_res[i]["context"]
                encoded_rxn_dict[key]["score"][i] = eval_res[i]["target"]["prob"]
                for cond in uncleaned_contexts[i][:5]:
                    if cond:
                        cond_dict[cond].append((key, i))

        self.encoded_rxn_dict = encoded_rxn_dict
        self.cond_dict = cond_dict

    # this function is not used
    def process_evaluation_results(self, results):
        """
        Process pre-computed condition and evaluation results
        """
        # Label rxns
        i = 0
        rxn_le = {}
        encoded_rxn_dict = {}
        for key, value in self.rxn_dict.items():
            rxn_le[i] = key
            encoded_rxn_dict[i] = value
            i += 1

        cond_dict = collections.defaultdict(list)
        for key, value in tqdm(encoded_rxn_dict.items()):
            rxn = rxn_le[key]
            result = results[rxn]
            uncleaned_contexts = [res["raw_context"] for res in result]
            eval_res = [res["evaluation"] for res in result]
            encoded_rxn_dict[key]["cond"] = {}
            encoded_rxn_dict[key]["score"] = {}
            for i in range(len(eval_res)):
                eval_res[i]["context"] = uncleaned_contexts[i][:5]
                encoded_rxn_dict[key]["cond"][i] = eval_res[i]["context"]
                encoded_rxn_dict[key]["score"][i] = eval_res[i]["target"]["prob"]
                for cond in uncleaned_contexts[i][:5]:
                    if cond:
                        cond_dict[cond].append((key, i))

        self.encoded_rxn_dict = encoded_rxn_dict
        self.cond_dict = cond_dict

    def optimize_on_graph(self, weights=None, decomposition=False):
        """
        Run optimization
        """
        weights = weights or [0.8, 0.1, 0.1]

        if self.scscorer is None:
            self.load()

        # real code
        num_rxns = len(self.encoded_rxn_dict)
        rxn_le = {}
        i = 0
        for key, value in self.rxn_dict.items():
            rxn_le[i] = key
            i += 1
        case = "opt_write"

        # # for testing purposes ONLY, directly load trees
        # case = 'case_2_copy'
        # with open(case + '/encoded_rxn_dict_with_cond_p3.pkl', 'rb') as RXN_DICT:
        #     encoded_rxn_dict = pickle.load(RXN_DICT, encoding="bytes")
        # with open(case + '/cond_dict_p3.pkl', 'rb') as COND_DICT:
        #     cond_dict = pickle.load(COND_DICT, encoding="bytes")
        # num_rxns = len(encoded_rxn_dict)
        # self.encoded_rxn_dict = encoded_rxn_dict
        # self.cond_dict = cond_dict
        # target_df = pd.read_csv(case + '/target_list.csv')
        # self.target_list = list(target_df.loc[target_df['numberofpaths'] > 0]['SMILES'])
        #
        # with open(case + '/reaction_dict.pickle', 'rb') as RD:
        #     rxn_dict = pickle.load(RD)
        # rxn_le = {}
        # encoded_rxn_dict = {}
        # i = 0
        # for key, value in rxn_dict.items():
        #     rxn_le[i] = key
        #     encoded_rxn_dict[i] = value
        #     i += 1

        target_dict = set(
            [
                Chem.MolToSmiles(Chem.MolFromSmiles(target), False) for target in self.target_list
            ]
        )
        # small target dict is just a deprecated name that is the same as target...
        # so that the later code do not need to be changed... not elegant at all...
        small_target_dict = target_dict

        # Calculate penalty
        for key, value in self.encoded_rxn_dict.items():
            self.encoded_rxn_dict[key]["penalty"] = {
                key: 1 / score if score > 0.05 else 20 for key, score in self.encoded_rxn_dict[key]["score"].items()
            }

        # Construct chemical dictionary
        chem_dict_start = {}
        chem_dict_tar = {}
        chem_dict_inter = {}
        chem_le = {}
        chem_le_rev = {}
        _id = 0
        for key, value in self.encoded_rxn_dict.items():
            for c, stoi in value.items():
                # print c
                if c == "cond" or c == "score" or c == "penalty":
                    continue
                if c not in chem_le:
                    chem_le[c] = _id
                    chem_le_rev[_id] = c
                    _id += 1
                if c in chem_dict_start:
                    chem_dict_start[c][1].append(key)
                    continue
                elif c in chem_dict_tar:
                    chem_dict_tar[c].append(key)
                    continue
                elif c in chem_dict_inter:
                    if stoi == 1:
                        chem_dict_inter[c][0].append(key)
                    else:
                        chem_dict_inter[c][1].append(key)
                    continue
                elif c in small_target_dict:
                    chem_dict_tar[c] = [key]
                else:
                    if c in self.start_set:
                        chem_dict_start[c] = [[], [key]]
                    else:
                        if stoi == 1:
                            chem_dict_inter[c] = [[key], []]
                        else:
                            chem_dict_inter[c] = [[], [key]]

        # Create dummy rxns
        _id = len(self.encoded_rxn_dict)
        dummy_edg_start = len(self.encoded_rxn_dict)
        for key in chem_dict_start.keys():
            self.encoded_rxn_dict[_id] = {
                key: 1,
                "cond": dict(zip(range(10), [[""]] * 10)),
                "score": dict(zip(range(10), [1] * 10)),
                "penalty": dict(zip(range(10), [0] * 10)),
            }
            chem_dict_start[key][0].append(_id)
            _id += 1
        dummy_edg = range(dummy_edg_start, _id)
        real_edg = range(dummy_edg_start)

        # Create a copy of reaction dictionary with only chemical information
        encoded_rxn_dict_chem_only = {}
        for key, value in self.encoded_rxn_dict.items():
            encoded_rxn_dict_chem_only[key] = {}
            for c, stoi in value.items():
                if c == "cond" or c == "score" or c == "penalty":
                    continue
                else:
                    encoded_rxn_dict_chem_only[key][c] = stoi

        # Calculate SCSCores
        encoded_start_dict = {}
        start_set = set([])
        scscore_dict = {}
        for key, value in chem_dict_start.items():
            start_set.add(chem_le[key])
            encoded_start_dict[chem_le[key]] = value
            scscore_dict[chem_le[key]] = self.scscorer.get_score_from_smiles(
                key, noprice=True
            )

        # Encode intermediates
        inter_set = set([])
        encoded_inter_dict = {}
        for key, value in chem_dict_inter.items():
            inter_set.add(chem_le[key])
            encoded_inter_dict[chem_le[key]] = value

        # Encode condition dictionary
        i = 0
        cond_le = {}
        cond_le_rev = {}
        encoded_cond_dict = {}
        for key, value in self.cond_dict.items():
            cond_le[i] = key
            cond_le_rev[key] = i
            encoded_cond_dict[i] = value
            i += 1

        # Encode target dictionary MAYBE NOT NECESSARY
        tar_set = set([])
        encoded_tar_dict = {}
        for key, value in chem_dict_tar.items():
            tar_set.add(chem_le[key])
            encoded_tar_dict[chem_le[key]] = value

        print("\n")
        print("number of starting materials: ", len(encoded_start_dict))
        print("number of intermediates: ", len(inter_set))
        print("number of catalysts/solvents/reagents: ", len(encoded_cond_dict))
        print("number of reactions: ", num_rxns)
        print("\n")

        # no decomposition
        print("\n")
        print("***************************************************************")
        print("Performing combined synthesis planning without decomposition...")
        print("***************************************************************")
        print("\n")
        weights = [float(weight) for weight in weights]
        # suffix = "_".join(map(str, weights)) + "_no_decomp"
        r = LpVariable.dicts(
            "reactions",
            self.encoded_rxn_dict.keys(),
            lowBound=0,
            upBound=len(small_target_dict),
            cat="Continuous",
        )
        rb = LpVariable.dicts("start", self.encoded_rxn_dict.keys(), cat="Binary")
        m = LpVariable.dicts(
            "cond",
            encoded_cond_dict.keys(),
            lowBound=0,
            upBound=1,
            cat="Continuous",
        )
        opt = LpVariable.dicts("option", self.encoded_rxn_dict.keys())
        for i in self.encoded_rxn_dict.keys():
            opt[i] = LpVariable.dicts(
                "option" + str(i),
                range(len(self.encoded_rxn_dict[i]["cond"])),
                lowBound=0,
                upBound=1,
                cat="Binary",
            )

        prob = LpProblem("Network analysis", LpMinimize)
        M = len(small_target_dict)
        # objective
        prob += (
                weights[0] * lpSum([rb[i] for i in dummy_edg])
                + weights[1] * lpSum([m[k] for k in cond_le])
                + weights[2]
                * lpSum(
            [
                lpSum(
                    [
                        self.encoded_rxn_dict[i]["penalty"][j] * opt[i][j]
                        for j in range(len(self.encoded_rxn_dict[i]["cond"]))
                    ]
                )
                for i in real_edg
            ]
        )
        )

        # constraints
        # for any target, choose only one pathway
        for target in tqdm(list(small_target_dict)):
            rxn_to_target = [
                key
                for key, value_dict in self.encoded_rxn_dict.items()
                if (target in value_dict) and (value_dict[target] == 1)
            ]
            rxn_from_target = [
                key
                for key, value_dict in self.encoded_rxn_dict.items()
                if (target in value_dict) and (value_dict[target] == -1)
            ]
            prob += lpSum([r[i] for i in rxn_to_target]) == 1 + lpSum(
                [r[i] for i in rxn_from_target]
            )

        # for all intermediates either some reaction in and some reaction out, or no reaction in or no reaction out

        for inter, related_rxns in tqdm(chem_dict_inter.items()):
            rxn_to_inter = related_rxns[0]
            rxn_from_inter = related_rxns[1]
            prob += lpSum([r[i] for i in rxn_to_inter]) == lpSum(
                [r[j] for j in rxn_from_inter]
            )

        for start, related_rxns in tqdm(chem_dict_start.items()):
            rxn_to_start = related_rxns[0]
            rxn_from_start = related_rxns[1]
            prob += lpSum([r[i] for i in rxn_to_start]) == lpSum(
                [r[j] for j in rxn_from_start]
            )

        # if one reaction uses the starting material is selected, the starting material is selected
        for key in tqdm(self.encoded_rxn_dict.keys()):
            prob += rb[key] * M >= r[key]
            prob += rb[key] <= r[key]

        for key in real_edg:
            prob += (
                    lpSum(
                        [
                            opt[key][j]
                            for j in range(len(self.encoded_rxn_dict[key]["cond"]))
                        ]
                    )
                    == rb[key]
            )

        for i in real_edg:
            for j in range(len(self.encoded_rxn_dict[i]["cond"])):
                for k in self.encoded_rxn_dict[i]["cond"][j]:
                    if k != "":
                        prob += m[cond_le_rev[k]] >= opt[i][j]

        # for key in encoded_rxn_dict.keys():
        #     prob+= rxn_vars[key]>=0
        #     prob+= rxn_vars[key]<=105
        #     prob+= rxn_bin_vars[key]*len(small_target_dict)>=rxn_vars[key]
        print("problem is set up, start solving...")

        with tempfile.TemporaryDirectory() as tmpdir:
            prob.writeLP(os.path.join(tmpdir, "askcos_graph_optimization.lp"))
            # prob.solve(GUROBI(timeLimit=86400))
            prob.solve()

        print("\n")
        print("***************************************************************")
        print("Summarizing optimal solution...")
        print("***************************************************************")
        print("\n")

        # no decomposition
        selected_rxns_list = []
        selected_rxns_id_list = []
        selected_rxns_times = []
        selected_cond_dict = {}
        for v in prob.variables():
            #     if 'reactions' in v.name and v.varValue>0.1 and 'bin' not in v.name:
            if "option" in v.name and v.varValue > 0.1:
                #         print(v.name, '=', v.varValue)
                rxn_no = int(v.name.split("_")[0][6:])
                cond_no = int(v.name.split("_")[1])
                if rxn_no in real_edg:
                    selected_rxns_id_list.append(rxn_no)
                    selected_rxns_list.append(rxn_le[rxn_no])
                    selected_rxns_times.append(int(v.varValue))
                    selected_cond_dict[rxn_no] = cond_no

        used_start = set()
        used_inter = set()
        used_cond = set()
        used_rxns = set()
        for rxn_id in selected_rxns_id_list:
            used_rxns.add(rxn_id)
            for chem in self.encoded_rxn_dict[int(rxn_id)].keys():
                if chem in chem_dict_start:
                    used_start.add(chem)
                elif chem in chem_dict_inter or (
                        chem in chem_dict_tar
                        and self.encoded_rxn_dict[int(rxn_id)][chem] == -1
                ):
                    used_inter.add(chem)
            for cond in self.encoded_rxn_dict[int(rxn_id)]["cond"][
                selected_cond_dict[int(rxn_id)]
            ]:
                if cond != "":
                    used_cond.add(cond)

        # print(len(selected_cond_dict))
        print("number of starting materials: ", len(used_start))
        print("number of intermediates: ", len(used_inter))
        print("number of catalysts/solvents/reagents: ", len(used_cond))


        print("\n")
        print("***************************************************************")
        print("Constructing trees...")
        print("***************************************************************")
        print("\n")

        def lookup_rxn(rxn):
            for node in self.graph["nodes"]:
                if node["type"] == "reaction" and node["id"] == rxn:
                    return node

        def lookup_chemical(smi):
            for node in self.graph["nodes"]:
                if node["type"] == "chemical" and node["id"] == smi:
                    return node

        # Look up chemicals and reactions information in the original graph
        used_start_dict = {}
        used_inter_dict = {}
        used_target_dict = {}
        used_rxn_dict = {}
        for start in used_start:
            used_start_dict[start] = lookup_chemical(start)
        for inter in used_inter:
            used_inter_dict[inter] = lookup_chemical(inter)
        for target in self.target_list:
            used_target_dict[target] = lookup_chemical(target)
        for rxn in used_rxns:
            used_rxn_dict[rxn] = lookup_rxn(rxn_le[rxn])

        def construct_tree_from_graph(
                target, used_inter_dict, used_start_dict, used_target_dict, used_rxn_dict
        ):
            def find_buyable_path(node, seen_chemicals):
                if node in used_start_dict:
                    return {
                        "is_chemical": True,
                        "smiles": node,
                        "as_reactant": used_start_dict[node]["as_reactant"],
                        "as_product": used_start_dict[node]["as_product"],
                        "purchase_price": used_start_dict[node]["purchase_price"],
                        "terminal": used_start_dict[node]["terminal"],
                        "id": used_start_dict[node]["id"],
                        "children": [],
                    }
                if node == target:
                    seen_chemicals.add(node)
                    new_node = {
                        "is_chemical": True,
                        "smiles": node,
                        "as_reactant": used_target_dict[node]["as_reactant"],
                        "as_product": used_target_dict[node]["as_product"],
                        "purchase_price": used_target_dict[node]["purchase_price"],
                        "terminal": used_target_dict[node]["terminal"],
                        "id": used_target_dict[node]["id"],
                        "children": [],
                    }
                    rxns = []
                    rxns_to_target = [
                        key
                        for key, value_dict in self.encoded_rxn_dict.items()
                        if (target in value_dict) and (value_dict[target] == 1)
                    ]
                    for rxn in rxns_to_target:
                        if rxn in used_rxn_dict:
                            rxns.append(rxn)
                    for rxn in rxns:
                        new_node["children"].append(
                            find_buyable_path(rxn, seen_chemicals)
                        )
                    if not any(new_node["children"]):
                        return
                    return new_node
                if node in used_rxn_dict:
                    # if node in seen_rxns:
                    #     return
                    # seen_rxns.add(node)
                    rxn = node
                    new_node = {
                        "is_reaction": True,
                        "smiles": rxn_le[rxn],
                        "plausibility": used_rxn_dict[rxn]["plausibility"],
                        "template_score": used_rxn_dict[rxn]["template_score"],
                        "rank": used_rxn_dict[rxn]["rank"],
                        "tforms": used_rxn_dict[rxn]["tforms"],
                        "num_examples": used_rxn_dict[rxn]["num_examples"],
                        "precursor_smiles": used_rxn_dict[rxn]["precursor_smiles"],
                        "rms_molwt": float(used_rxn_dict[rxn]["rms_molwt"]),
                        "num_rings": used_rxn_dict[rxn]["num_rings"],
                        "scscore": used_rxn_dict[rxn]["scscore"],
                        "forward_score": self.encoded_rxn_dict[rxn]["score"][
                            selected_cond_dict[rxn]
                        ],
                        "necessary_reagent": self.encoded_rxn_dict[rxn]["cond"][
                            selected_cond_dict[rxn]
                        ],
                        "children": [],
                        "id": rxn_le[rxn],
                    }

                    chemicals = [
                        key
                        for key, value in self.encoded_rxn_dict[rxn].items()
                        if value == -1
                    ]
                    for chemical in chemicals:
                        new_node["children"].append(
                            find_buyable_path(chemical, seen_chemicals)
                        )
                    if not any(new_node["children"]):
                        return
                    return new_node
                if node in used_inter_dict:
                    if node in seen_chemicals:
                        return
                    seen_chemicals.add(node)
                    inter = node
                    new_node = {
                        "is_chemical": True,
                        "smiles": node,
                        "as_reactant": used_inter_dict[node]["as_reactant"],
                        "as_product": used_inter_dict[node]["as_product"],
                        "purchase_price": used_inter_dict[node]["purchase_price"],
                        "terminal": used_inter_dict[node]["terminal"],
                        "id": used_inter_dict[node]["id"],
                        "children": [],
                    }
                    rxns = []
                    try:
                        rxns_to_inter = chem_dict_inter[inter][0]
                    except Exception:
                        # this exception handles when the intermidiate is also a target in the reaction network
                        rxns_to_inter = [
                            key
                            for key, value_dict in self.encoded_rxn_dict.items()
                            if (inter in value_dict) and (value_dict[inter] == 1)
                        ]
                    for rxn in rxns_to_inter:
                        if isinstance(used_rxns, dict):
                            if rxn in used_rxns and used_rxns[rxn] > 0:
                                rxns.append(rxn)
                                used_rxns[rxn] -= 1
                                break
                        else:
                            if rxn in used_rxns:
                                rxns.append(rxn)
                    for rxn in rxns:
                        new_node["children"].append(
                            find_buyable_path(rxn, seen_chemicals)
                        )
                    if not any(new_node["children"]):
                        return
                    return new_node

            return find_buyable_path(target, set())

        def get_cum_score_from_tree(tree):
            cum_score = 1

            if tree["children"]:
                if "is_reaction" in tree:
                    cum_score = tree["forward_score"]
                for child in tree["children"]:
                    if "is_chemical" in tree:
                        cum_score = get_cum_score_from_tree(child)
                    else:
                        cum_score *= get_cum_score_from_tree(child)
            return cum_score

        trees = []
        for target in small_target_dict:
            tree = construct_tree_from_graph(
                target,
                used_inter_dict,
                used_start_dict,
                used_target_dict,
                used_rxn_dict,
            )
            trees.append({"tree": tree})
        return trees
        #     print(get_cum_score_from_tree(tree))
        # create_tree_html(trees, case+'/'+suffix)
        # print('Done! See results file at {}'.format(case+'/'+suffix+'.html'))


test_data = os.path.join(os.path.dirname(__file__), "test_data")

"""Test the reaction graph optimizer."""
targets = ["CN(C)CCOC(c1ccccc1)c1ccccc1"]

with open(os.path.join(test_data, "test_graph.json"), "r") as f:
    graph = json.load(f)

opt = ReactionGraphOptimizer()
opt.load()
opt.preprocess_graph(targets, graph)
opt.predict_conditions_and_evaluate()
opt_tree = opt.optimize_on_graph()

with open(os.path.join(test_data, "result.json"), "r") as f:
    expected = json.load(f)

from askcos.utilities.testing import assert_almost_equal
assert_almost_equal(opt_tree, expected)
