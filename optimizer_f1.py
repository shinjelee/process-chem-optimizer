"""
start from scratch
"""
import collections
import os
import tempfile

import networkx as nx
from pulp import LpVariable, LpProblem, LpMinimize, lpSum
from rdkit import Chem
from tqdm import tqdm

import askcos.global_config as gc
from askcos.retrosynthetic.mcts.utils import prune
from askcos.utilities.contexts import clean_contexts
# from askcos.utilities.io.logger import MyLogger

# MyLogger.initialize_logFile()

class ReactionGraphOptimizer:
    def __init__(self, condition_recommender=None, evaluator=None, scscorer=None):
        """Initialize"""
        self.chem_dict_start = None
        self.chem_dict_targ = None
        self.chem_dict_inter = None
        self.chem_le = None
        self.chem_le_rev = None
        self.condition_recommender = condition_recommender
        self.evaluator = evaluator
        self.scscorer = scscorer  # synthetic complexity score 1-5, remove later, no need for this work

        self.graph = None
        self.rxn_dict = None  # reactions dictionary
        self.target_list = None  # targets list
        self.start_set = None  # starting materials set
        self.encoded_rxn_dict = None  # encoded reactions dictionary
        self.cond_dict = None  # reaction conditions dictionary

    def load(self):
        """
        Load necessary models:
            condition recommender = v2
            evaluator = WLN or Graph2SMILES
            solvent scorer = lookup table
            PMI calculator = mathematical expression
        """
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
            # forward predictor
            # template_free neural network (WLN) -> Graph2SMILES
            from askcos.synthetic.evaluation.evaluator import Evaluator
            self.evaluator = Evaluator()

        if self.scscorer is None:
            from askcos.prioritization.precursors.scscore import SCScorePrecursorPrioritizer
            self.scscorer = SCScorePrecursorPrioritizer()
            self.scscorer.load_model(model_tag="1024bool")

    def preprocess_graph(self, targets, graph):
        """
        Preprocess the tree builder graph to extract necessary data from it

        Args:
            targets (list): list of target molecules' SMILES
            graph (dictionary): tree builder reaction network in node-link format
        """
        # prune the graph first to remove all non-terminal chemical nodes
        nx_graph = nx.node_link_graph(graph)  # data to graph
        nx_graph = prune(nx_graph, root=targets[0])

        self.graph = nx.node_link_data(nx_graph)  # graph to data
        self.rxn_dict = {}
        self.target_list = {}
        self.start_set = set()

        for node in graph["nodes"]:
            if node["type"] == "reaction":
                rxn = node["id"]
                if rxn not in self.rxn_dict:
                    self.rxn_dict[rxn] = {}  # create sub-dict
                rcts = rxn.split(">>")[0]  # reactants
                prd = rxn.split(">>")[1]  # product
                for rct in rcts.split("."):
                    self.rxn_dict[rxn][rct] = -1
                self.rxn_dict[rxn][prd] = 1
                plaus = node["plausibility"]
                self.rxn_dict[rxn]["plausibility"] = plaus

            elif node["type"] == "chemical" and node["terminal"]:
                # starting materials are chemical and terminal
                self.start_set.add(node["id"])

        self.target_list = targets

    def predict_conditions_and_evaluate(self):
        """
        Predict the reaction conditions for all reactions and evaluate them
        """
        if self.condition_recommender is None or self.evaluator is None:
            self.load()

        # label reactions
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
            rsmi = rxn.split(">>")[0]  # reactants' SMILES
            psmi = rxn.split(">>")[1]  # product's SMILES
            uncleaned_contexts = self.condition_recommender.get_n_conditions(
                rxn,
                n=1,
                return_separate=True
            )  # ten conditions (contexts)
            contexts = self.condition_recommender.postprocess(uncleaned_contexts)  # names (catalyst, solvent, reagent)
            contexts = clean_contexts(contexts)  # prepare for forward evaluator
            try:
                eval_result = self.evaluator.evaluate(rsmi, psmi, contexts)
            except Exception as e:
                print(e)
                eval_result = [{"target": {"prob": 0}}] * len(uncleaned_contexts)

            encoded_rxn_dict[key]["cond"] = {}  # create sub-dict
            encoded_rxn_dict[key]["score"] = {} # create sub-dict
            for i in range(len(eval_result)):
                eval_result[i]["context"] = uncleaned_contexts[i][:5]  # 1 catalyst, 2 solvents, 2 reagents
                encoded_rxn_dict[key]["cond"][i] = eval_result[i]["context"]
                encoded_rxn_dict[key]["score"][i] = eval_result[i]["target"]["prob"]
                for cond in uncleaned_contexts[i][:5]:
                    if cond:
                        cond_dict[cond].append((key, i))

        self.encoded_rxn_dict = encoded_rxn_dict
        self.cond_dict = cond_dict

    def optimize_on_graph(self, weights=None):
        """
        Run optimization

        :param weights: (0.2, 0.2, 0.2, 0.2, 0.2)
        :return: optimized tree
        """
        weights = weights or [0.1, 0.1, 0.8]

        if self.scscorer is None:
            self.load()

        # real code
        num_rxns = len(self.encoded_rxn_dict)  # 16
        i = 0
        rxn_le = {}
        for key, value in self.rxn_dict.items():
            rxn_le[i] = key
            i += 1

        # canonical
        target_dict = set(
            [
                Chem.MolToSmiles(Chem.MolFromSmiles(target), False) for target in self.target_list
            ]
        )
        small_target_dict = target_dict

        # calculate a penalty
        # for key, value in self.encoded_rxn_dict.items():
        #     self.encoded_rxn_dict[key]["penalty"] = {
        #         key: score for key, score in self.encoded_rxn_dict[key]["score"].items()
        #     }

        for key, value in self.encoded_rxn_dict.items():
            self.encoded_rxn_dict[key]["penalty"] = {
                key_opt: self.encoded_rxn_dict[key]["plausibility"] for key_opt in self.encoded_rxn_dict[key]["score"]
            }

        # construct chemical dictionaries
        chem_dict_start = {}  # starting materials
        chem_dict_targ = {}  # targets
        chem_dict_inter = {}  # intermediates
        chem_le = {}
        chem_le_rev = {}  # reverse
        _id = 0
        for key, value in self.encoded_rxn_dict.items():
            for c, stoi in value.items():
                if c == "cond" or c == "score" or c == "penalty":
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

        # create dummy reactions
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
        dummy_edg = range(dummy_edg_start, _id) # thirteen fake reaction nodes 16-28
        real_edg = range(dummy_edg_start)       # sixteen real reaction nodes 0-15

        # encode start dictionary
        encoded_start_dict = {}
        for key, value in chem_dict_start.items():
            encoded_start_dict[chem_le[key]] = value

        # encode intermediate set
        inter_set = set([])
        for key, value in chem_dict_inter.items():
            inter_set.add(chem_le[key])

        # encode condition dictionary
        i = 0
        cond_le = {}
        cond_le_rev = {}
        encoded_cond_dict = {}
        for key, value in self.cond_dict.items():
            cond_le[i] = key
            cond_le_rev[key] = i
            encoded_cond_dict[i] = value
            i += 1

        print("\n")
        print("number of starting materials: ", len(encoded_start_dict))
        print("number of intermediates: ", len(inter_set))
        print("number of catalysts/solvents/reagents: ", len(encoded_cond_dict))
        print("number of reactions: ", num_rxns)
        print("\n")

        print("\n")
        print("*************************************************")
        print("Performing process chemical synthesis planning...")
        print("*************************************************")
        print("\n")

        weights = [float(weight) for weight in weights]

        r = LpVariable.dicts(
            "flow",
            self.encoded_rxn_dict.keys(),
            lowBound=0,
            upBound=len(small_target_dict), # upBound=1
            cat="Continuous",
        )
        rb = LpVariable.dicts(
            "reaction",
            self.encoded_rxn_dict.keys(),   # 0-28
            cat="Binary",
        )
        m = LpVariable.dicts(
            "csr",
            encoded_cond_dict.keys(),   # 0-52
            lowBound=0,
            upBound=1,
            cat="Continuous",
        )
        optn = LpVariable.dicts(
            "option",
            self.encoded_rxn_dict.keys(),
        )
        for i in self.encoded_rxn_dict.keys():
            optn[i] = LpVariable.dicts(
                "option" + str(i),
                range(len(self.encoded_rxn_dict[i]["cond"])),
                lowBound=0,
                upBound=1,
                cat="Binary",
            )

        prob = LpProblem("Network analysis", LpMinimize)
        const = len(small_target_dict)

        prob += (
            weights[0] * lpSum([rb[i] for i in dummy_edg])
            + weights[1] * lpSum([m[k] for k in cond_le])
            + weights[2] * lpSum([
            lpSum([
                self.encoded_rxn_dict[i]["penalty"][j] * optn[i][j] for j in range(len(self.encoded_rxn_dict[i]["cond"]))
            ]) for i in real_edg
        ])
        )

        # flow constraints
        # choose only one pathway for a target
        for target in tqdm(list(small_target_dict)):
            rxn_to_target = [
                key for key, value_dict in self.encoded_rxn_dict.items()
                if (target in value_dict) and (value_dict[target] == 1)
            ]
            rxn_from_target = [
                key for key, value_dict in self.encoded_rxn_dict.items()
                if (target in value_dict) and (value_dict[target] == -1)
            ]
            prob += lpSum([r[i] for i in rxn_to_target]) == 1 + lpSum([r[i] for i in rxn_from_target])

        # for all intermediates, either some reaction in and some reaction out, or no reaction in and no reaction out
        for inter, related_rxns in tqdm(chem_dict_inter.items()):
            rxn_to_inter = related_rxns[0]
            rxn_from_inter = related_rxns[1]
            prob += lpSum([r[i] for i in rxn_to_inter]) == lpSum([r[j] for j in rxn_from_inter])

        # starting materials are treated the same as intermediates
        for start, related_rxns in tqdm(chem_dict_start.items()):
            rxn_to_start = related_rxns[0]
            rxn_from_start = related_rxns[1]
            prob += lpSum([r[i] for i in rxn_to_start]) == lpSum([r[i] for i in rxn_from_start])

        # reaction selection constraints
        for key in tqdm(self.encoded_rxn_dict.keys()):
            prob += rb[key] * const >= r[key]
            prob += rb[key] <= r[key]

        # condition set selection constraints (sum-to-one constraints)
        for key in real_edg:
            prob += (lpSum([optn[key][j] for j in range(len(self.encoded_rxn_dict[key]["cond"]))]) == rb[key])

        # chemical selection constraints for reaction conditions
        for i in real_edg:
            for j in range(len(self.encoded_rxn_dict[i]["cond"])):
                for k in self.encoded_rxn_dict[i]["cond"][j]:
                    if k != "":
                        prob += m[cond_le_rev[k]] >= optn[i][j]

        print("optimization problem is set up, start solving...")

        with tempfile.TemporaryDirectory() as tmpdir:
            prob.writeLP(os.path.join(tmpdir, "askcos_optimization_prob.lp"))
            prob.solve()

        print("\n")
        print("*************************************************")
        print("Summarizing optimal solution...")
        print("*************************************************")
        print("\n")

        selected_rxns_list = []
        selected_rxns_times_list = []
        selected_rxns_id_list = []
        selected_cond_dict = {}
        for v in prob.variables():
            print(v.name, "=", v.varValue)
            if "option" in v.name and v.varValue > 0.1:
                print(v.name, "=", v.varValue)
                rxn_no = int(v.name.split("_")[0][6:])
                cond_no = int(v.name.split("_")[1])
                if rxn_no in real_edg:
                    selected_rxns_id_list.append(rxn_no)
                    selected_rxns_times_list.append(int(v.varValue))
                    selected_rxns_list.append(rxn_le[rxn_no])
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
                elif chem in chem_dict_inter or (chem in chem_dict_targ and self.encoded_rxn_dict[int(rxn_id)][chem] == -1):
                    used_inter.add(chem)
            for cond in self.encoded_rxn_dict[int(rxn_id)]["cond"][selected_cond_dict[int(rxn_id)]]:
                if cond != "":
                    used_cond.add(cond)

        print(len(selected_cond_dict))
        print("number of starting materials: ", len(used_start))
        print("number of intermediates: ", len(used_inter))
        print("number of catalysts/solvents/reagents: ", len(used_cond))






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
    opt.load()
    opt.preprocess_graph(targets, graph)
    opt.predict_conditions_and_evaluate()
    opt.optimize_on_graph()
    # print(opt_tree)
