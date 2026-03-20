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
# import tempfile

import networkx as nx
# from pulp import LpVariable, LpProblem, LpMinimize, lpSum
# from rdkit import Chem
from tqdm import tqdm

import askcos.global_config as gc
from askcos.retrosynthetic.mcts.utils import prune
from askcos.utilities.contexts import clean_contexts
from askcos.utilities.io.logger import MyLogger

MyLogger.initialize_logFile()


class ReactionGraphOptimizer:
    def __init__(self, condition_recommender=None, evaluator=None):
        self.condition_recommender = condition_recommender
        self.evaluator = evaluator

        self.graph = None
        self.rxn_dict = None            # reaction dictionary
        self.target_list = None         # targets list
        self.start_set = None           # starting material set
        self.encoded_rxn_dict = None    # encoded reactions dictionary
        self.cond_dict = None           # reaction conditions dictionary

    def load(self):
        """Load necessary models"""
        if self.condition_recommender is None:
            # use the version that returns conditions separately (V1)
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
            )  # 3 conditions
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

    def filter_reactions(self, threshold=0.2):
        """
        Filter out reactions with all condition scores below the threshold
        
        Args:
            threshold (float): Minimum feasibility score required (default: 0.2)
                              Reactions where all conditions score below this are removed
        
        Returns:
            dict: Filtered encoded_rxn_dict containing only feasible reactions
        """
        if self.encoded_rxn_dict is None:
            raise ValueError("Must run predict_conditions_and_evaluate() before filtering")
        
        filtered_rxn_dict = {}
        removed_reactions = []
        
        for rxn_id, rxn_data in self.encoded_rxn_dict.items():
            # Check if any condition meets the threshold
            max_score = max(rxn_data["score"].values()) if rxn_data["score"] else 0
            
            if max_score >= threshold:
                filtered_rxn_dict[rxn_id] = rxn_data
            else:
                removed_reactions.append((rxn_id, max_score))
        
        # Log filtering results
        print(f"\nFiltering reactions with threshold = {threshold}")
        print(f"Original reactions: {len(self.encoded_rxn_dict)}")
        print(f"Filtered reactions: {len(filtered_rxn_dict)}")
        print(f"Removed reactions: {len(removed_reactions)}")
        
        if removed_reactions:
            print(f"\nRemoved reaction details:")
            for rxn_id, score in removed_reactions:
                print(f"  Reaction {rxn_id}: max score = {score:.4f}")
        
        # Update the encoded_rxn_dict with filtered version
        self.encoded_rxn_dict = filtered_rxn_dict
        
        return filtered_rxn_dict


if __name__ == "__main__":

    import json

    targets = ["CN(C)CCOC(c1ccccc1)c1ccccc1"]

    with open(os.path.join("test_graph.json"), "r") as f:
        graph = json.load(f)

    opt = ReactionGraphOptimizer()
    opt.load()
    opt.preprocess_graph(targets, graph)
    opt.predict_conditions_and_evaluate()
    opt.filter_reactions()
    # opt_tree = opt.optimize_on_graph()
    # print(opt_tree)
