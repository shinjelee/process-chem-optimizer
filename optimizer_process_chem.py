"""
start from scratch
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


class ReactionGraphOptimizer:
    def __init__(self, condition_recommender=None, evaluator=None, scscorer=None, **kwargs):
        """Initialize"""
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
            evaluator = WLN or graph2smiles
            solvent scorer = lookup table
            PMI calculator = simple mathematical expression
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
            # template_free neural network (WLN) -> graph2smiles
            from askcos.synthetic.evaluation.evaluator import Evaluator
            self.evaluator = Evaluator()

        if self.scscorer is None:
            from askcos.prioritization.precursors.scscore import SCScorePrecursorPrioritizer
            self.scscorer = SCScorePrecursorPrioritizer()
            self.scscorer.load_model(model_tag="1024bool")

    def preprocess_graph(self, targets, graph):
        """
        Preprocess the tree builder graph to extract necessary data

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
                    self.rxn_dict[rxn] = {}  # initialize?
                rcts = rxn.split(">>")[0]  # reactants
                prd = rxn.split(">>")[1]  # product
                for rct in rcts.split("."):
                    self.rxn_dict[rxn][rct] = -1
                self.rxn_dict[rxn][prd] = 1
            elif node["type"] == "chemical" and node["terminal"]:
                # starting materials are chemical and terminal
                self.start_set.add(node["id"])

        self.target_list = targets

    def predict_conditions_and_evaluate(self):
        """
        Predict the reaction conditions and evaluate them for all reactions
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
            rsmi = rxn.split(">>")[0]  # reactants
            psmi = rxn.split(">>")[1]  # product
            uncleaned_contexts = self.condition_recommender.get_n_conditions(
                rxn,
                n=3,
                return_separate=True
            )  # ten conditions (contexts)
            contexts = self.condition_recommender.postprocess(uncleaned_contexts)  # names (catalyst, solvent, reagent)
            contexts = clean_contexts(contexts)  # prepare for forward evaluator
            try:
                eval_result = self.evaluator.evaluate(rsmi, psmi, contexts)
            except Exception as e:
                print(e)
                eval_result = [{"target": {"prob": 0}}] * len(uncleaned_contexts)

            encoded_rxn_dict[key]["cond"] = {}
            encoded_rxn_dict[key]["score"] = {}
            for i in range(len(eval_result)):
                eval_result[i]["context"] = uncleaned_contexts[i][:5]
                encoded_rxn_dict[key]["cond"][i] = eval_result[i]["context"]
                encoded_rxn_dict[key]["score"][i] = eval_result[i]["target"]["prob"]
                for cond in uncleaned_contexts[i][:5]:
                    if cond:
                        cond_dict[cond].append((key, i))

        self.encoded_rxn_dict = encoded_rxn_dict
        self.cond_dict = cond_dict

    def optimize_on_graph(self, weights=None):
        """
        :param weights: (0.25, 0.25, 0.25, 0.25)
        :return:
        """
        weights = weights or [0.25, 0.25, 0.25, 0.25]

        if self.scscorer is None:
            self.load()

        # real code
        num_rxns = len(self.encoded_rxn_dict)  # 16
        i = 0
        rxn_le = {}
        for key, value in self.rxn_dict.items():
            rxn_le[i] = key
            i += 1

        target_dict = set(
            [
                Chem.MolToSmiles(Chem.MolFromSmiles(target), False) for target in self.target_list
            ]
        )
        small_target_dict = target_dict


if __name__ == "__main__":
    test_data = os.path.join(os.path.dirname(__file__), "test_data")

    """Test the reaction graph optimizer"""
    targets = ["CN(C)CCOC(c1ccccc1)c1ccccc1"]
    # targets = ["COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"]

    # edges -> links; from -> source; to -> target; add ("directed":true,"multigraph":false,"graph":{},)
    with open(os.path.join(test_data, "test_graph.json"), "r") as f:
        graph = json.load(f)

    opt = ReactionGraphOptimizer()
    opt.load()
    opt.preprocess_graph(targets, graph)
    opt.predict_conditions_and_evaluate()
    opt.optimize_on_graph()
