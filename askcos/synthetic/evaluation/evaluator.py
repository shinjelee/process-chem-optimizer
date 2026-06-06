import rdkit.Chem as Chem

from askcos.global_config import fastfilter, templatefree
# from askcos.synthetic.evaluation.fast_filter import FastFilterScorer
from askcos.synthetic.evaluation.template_free import TemplateFreeNeuralNetScorer
from askcos.utilities.io.logger import MyLogger

evaluator_loc = "evaluator"


class Evaluator:
    """Evaluates forward synthetic reactions.

    The evaluator object uses any type of scorer with at least the
    'get_scored_outcomes' method and any type of transformer with at least a
    'get_outcomes' method.
    The outcomes are scored and the results of the scoring can be returned in
    several ways.
    This is the major object that should be used in the synthetic evaluation
    direction.

    Attributes:
        scorers (dict of {str: model}): Scorers used to evaluate the reactions.
    """

    def __init__(self):
        """Initializes Evaluator."""
        self.scorers = {}

    def evaluate(
        self,
        reactant_smiles,
        target,
        contexts,
        forward_scorer=templatefree,
        top_n=100,
        return_all_outcomes=False,
        isomeric_smiles=False,
        **kwargs
    ):
        """??

        Args:
            reactant_smiles (str): SMILES string of reactants.
            target (str): SMILES string of target molecule.
            contexts (list of 6-tuples of (int, str, str, str, str, str)):
                Reaction conditions to evaluate under.
            forward_scorer (str, optional): Specifies scorer to be used for
                forward direction. (default: {'Template_Free'})
            top_n (int, optional): Maximum number of outcomes to evaluate for
                each product?? (default: {100})
            return_all_outcomes (bool, optional): ?? (default: {False})
            isomeric_smiles (bool, optional): Whether to use isomeric SMILES input
                (default: {False})
            **kwargs: Additional optional arguments. Used for mincount and
                passed to evaluate of scorer.
        """
        target = Chem.MolToSmiles(Chem.MolFromSmiles(target), isomeric_smiles)

        if not self.scorers:
            self.load_scorers()

        if not forward_scorer:
            MyLogger.print_and_log(
                "Cannot evaluate a reaction without a forward scoring method. Exiting...",
                evaluator_loc,
                level=3,
            )
        else:
            scorer = self.scorers[forward_scorer]
            if forward_scorer == fastfilter:
                all_outcomes = scorer.evaluate(reactant_smiles, target, **kwargs)
            else:
                all_outcomes = scorer.evaluate(
                    reactant_smiles, contexts, top_n=top_n, **kwargs
                )

            # output:
            # - top product for each context + score
            # - rank and score for target
            evaluation_results = []
            for i, outcomes in enumerate(all_outcomes):
                evaluation_result = {"context": contexts[i]}
                if return_all_outcomes:
                    evaluation_result["outcomes"] = outcomes[:top_n]

                evaluation_result["top_product"] = {
                    "smiles": outcomes[0]["outcome"]["smiles"],
                    "template_ids": outcomes[0]["outcome"]["template_ids"],
                    "num_examples": outcomes[0]["outcome"]["num_examples"],
                    "rank": outcomes[0]["rank"],
                    "score": outcomes[0]["score"],
                    "prob": outcomes[0]["prob"],
                }
                evaluation_result["number_of_outcomes"] = len(outcomes)
                found_target = False
                for outcome in outcomes:
                    outcome_smiles = outcome["outcome"]["smiles"]
                    if target == outcome_smiles:
                        found_target = True
                        evaluation_result["target"] = {
                            "smiles": outcome["outcome"]["smiles"],
                            "template_ids": outcome["outcome"]["template_ids"],
                            "num_examples": outcome["outcome"]["num_examples"],
                            "rank": outcome["rank"],
                            "score": outcome["score"],
                            "prob": outcome["prob"],
                        }
                if not found_target:
                    MyLogger.print_and_log(
                        "Target not found in outcomes! Returning 0 as score.",
                        evaluator_loc,
                        level=2,
                    )
                    MyLogger.print_and_log(
                        "The expected outcome of {} was {} ({})".format(
                            reactant_smiles,
                            evaluation_result["top_product"]["smiles"],
                            evaluation_result["top_product"]["prob"],
                        ),
                        evaluator_loc,
                        level=2,
                    )
                    evaluation_result["target"] = {
                        "smiles": target,
                        "template_ids": [],
                        "num_examples": 0,
                        "rank": 0,
                        "score": 0.0,
                        "prob": 0.0,
                    }
                evaluation_results.append(evaluation_result)

            return evaluation_results

    def load_scorers(self):
        """Loads the scorers used for evaluation."""
        # self.scorers[fastfilter] = FastFilterScorer()
        # self.scorers[fastfilter].load()
        self.scorers[templatefree] = TemplateFreeNeuralNetScorer()
        self.scorers[templatefree].load()


if __name__ == "__main__":

    MyLogger.initialize_logFile()
    evaluator = Evaluator()

    import sys

    if len(sys.argv) > 1:
        react = str(sys.argv[1])
    else:
        react = "CCCCO.CCCCBr"

    res = evaluator.evaluate(
        react, "O=C1CCCCCCCO1", [[]], forward_scorer=templatefree, return_all_outcomes=True
    )
    print(res)
