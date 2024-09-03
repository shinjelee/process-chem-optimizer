import numpy as np
from scipy.special import softmax

import askcos.global_config as gc
from askcos.prioritization.prioritizer import Prioritizer
from askcos.utilities.fingerprinting import mol_smi_to_morgan_fp

relevance_template_prioritizer_loc = "relevance_template_prioritizer"


class RelevanceTemplatePrioritizer(Prioritizer):
    """A template Prioritizer based on template relevance.

    Attributes:
        fp_length (int): Fingerprint length.
        fp_radius (int): Fingerprint radius.
    """

    def __init__(self, fp_length=2048, fp_radius=2, normalized=True, template_set=None):
        self.fp_length = fp_length
        self.fp_radius = fp_radius
        self.normalized = normalized
        self.model = None
        self.template_set = template_set

    def load_model(self, model_path=None, model_name="reaxys", **kwargs):
        """Loads a model to predict template priority. Accepts a model path or
        a model name for retrieving the model path from global config.
        The model path is prioritized over model name if both are specified.

        Args:
            model_path (str): Path to keras saved model to be loaded with
                tf.keras.models.load_model
            model_name (str): Name for getting model path from global config
            **kwargs: passed to load_model to allow loading of custom_objects
        """
        # Import only if loading a model from file
        import tensorflow as tf

        if model_path is None:
            if model_name is not None:
                model_path = gc.RELEVANCE_TEMPLATE_PRIORITIZATION[model_name][
                    "model_path"
                ]
                self.template_set = gc.RELEVANCE_TEMPLATE_PRIORITIZATION[model_name][
                    "template_set"
                ]
            else:
                raise ValueError("Need either model name or path to load model.")

        self.model = tf.keras.models.load_model(model_path, **kwargs)
        self.normalized = (
            self.model.get_layer(index=-1).get_config().get("activation") == "softmax"
        )

    def smiles_to_fp(self, smiles):
        """Converts SMILES string to fingerprint for use with template relevance model.

        Args:
            smiles (str): SMILES string to convert to fingerprint

        Returns:
            np.ndarray of np.float32: Fingerprint for given SMILES string.

        """
        return mol_smi_to_morgan_fp(
            smiles, radius=self.fp_radius, length=self.fp_length, useChirality=True
        )

    def predict(self, smiles, max_num_templates=None, max_cum_prob=None):
        """Predicts template priority given a SMILES string.

        Args:
            smiles (str): SMILES string of input molecule
            max_num_templates (int, optional): maximum number of templates to
                return {default = None}
            max_cum_prob (float, optional): maximum cumulative probability of
                template relvance scores. This is used to limit the number of
                templates that get returned {default = None}

        Returns:
            (scores, indices): np.ndarrays of scores and indices for
                prioritized templates
        """
        fp = self.smiles_to_fp(smiles).reshape(1, -1)
        scores, indices = self.process_scores(self.model.predict(fp))
        return self.truncate(
            scores,
            indices,
            max_num_templates=max_num_templates,
            max_cum_prob=max_cum_prob,
        )

    def process_scores(self, scores):
        """Applies softmax and sorts output scores from model.

        Args:
            scores (np.ndarray): output scores from model

        Returns:
            (scores, indices): np.ndarrays of scores and indices for
                prioritized templates
        """
        scores = scores.reshape(-1)
        if not self.normalized:
            scores = softmax(scores)
        indices = np.argsort(-scores)
        scores = scores[indices]
        return scores, indices

    def truncate(self, scores, indices, max_num_templates=None, max_cum_prob=None):
        """Truncates scores and indices based on provided options.

        Args:
            scores (np.ndarray): template prioritizer scores
            indices (np.ndarray): template indices
            max_num_templates (int, optional): maximum number of templates to
                return {default = None}
            max_cum_prob (float, optional): maximum cumulative probability of
                template relvance scores. This is used to limit the number of
                templates that get returned {default = None}

        Returns:
            (scores, indices): np.ndarrays of scores and indices for
                prioritized templates
        """
        if max_num_templates is not None:
            indices = indices[:max_num_templates]
            scores = scores[:max_num_templates]

        if max_cum_prob is not None:
            exceeds = np.nonzero(np.cumsum(scores) >= max_cum_prob)[0]
            if exceeds.size:
                # Include the prediction which exceeds max_cum_prob
                max_index = exceeds[0] + 1
                scores = scores[:max_index]
                indices = indices[:max_index]

        return scores, indices


if __name__ == "__main__":
    model = RelevanceTemplatePrioritizer()
    model.load_model()
    smis = ["CCCOCCC", "CCCNc1ccccc1"]
    for smi in smis:
        lst = model.predict(smi)
        print("{} -> {}".format(smi, lst))
