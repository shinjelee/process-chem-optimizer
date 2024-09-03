import os
import pickle

import numpy as np
import pytest

from askcos.prioritization.templates.relevance import RelevanceTemplatePrioritizer


@pytest.fixture(scope="module", params=["reaxys", "pistachio"])
def template_prioritizer(request):
    model = request.param
    prioritizer = RelevanceTemplatePrioritizer()
    prioritizer.load_model(model_name=model)
    return prioritizer


class TestTemplateRelevance:
    def test_normalized(self, template_prioritizer):
        """Test that normalized attribute is set correctly"""
        if template_prioritizer.template_set == "reaxys":
            assert not template_prioritizer.normalized
        else:
            assert template_prioritizer.normalized

    @pytest.mark.parametrize(
        "test_case",
        enumerate(
            [
                ("CCCOCCC", 100, 0.995),
                ("CCCNc1ccccc1", 100, 0.995),
                ("OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F", 100, 0.995),
                ("CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21", 100, 0.995),
            ]
        ),
    )
    def test_predict(self, test_case, template_prioritizer):
        """Test the overall prediction workflow"""
        i, args = test_case
        model = template_prioritizer.template_set

        scores, indices = template_prioritizer.predict(*args)

        filename = f"{model}_test_{i}.pkl"
        filepath = os.path.join(os.path.dirname(__file__), "test_data", filename)

        if os.path.isfile(filepath):
            with open(filepath, "rb") as f:
                expected = pickle.load(f)

            assert len(expected[0]) == len(scores)
            assert len(expected[1]) == len(indices)
            assert np.allclose(expected[0], scores)
            assert np.array_equal(expected[1], indices)
        else:
            with open(filepath, "wb") as f:
                pickle.dump((scores, indices), f)

    def test_process_scores(self):
        """Test the process_scores method with normalized=True"""
        prioritizer = RelevanceTemplatePrioritizer(normalized=True)
        input_scores = np.array([1, 2, 3, 4, 5])
        expected_scores = np.array([5, 4, 3, 2, 1])
        expected_indices = np.array([4, 3, 2, 1, 0])
        output_scores, output_indices = prioritizer.process_scores(input_scores)
        assert np.array_equal(output_scores, expected_scores)
        assert np.array_equal(output_indices, expected_indices)

    def test_process_scores_normalize(self):
        """Test the process_scores method with normalized=False"""
        prioritizer = RelevanceTemplatePrioritizer(normalized=False)
        input_scores = np.array([1, 2, 3, 4, 5])
        expected_scores = np.array(
            [0.63640865, 0.23412166, 0.08612854, 0.03168492, 0.01165623]
        )
        expected_indices = np.array([4, 3, 2, 1, 0])
        output_scores, output_indices = prioritizer.process_scores(input_scores)
        assert np.allclose(output_scores, expected_scores)
        assert np.array_equal(output_indices, expected_indices)

    def test_truncate_1(self):
        """Test the truncate method"""
        prioritizer = RelevanceTemplatePrioritizer()
        input_scores = np.array(
            [0.63640865, 0.23412166, 0.08612854, 0.03168492, 0.01165623]
        )
        input_indices = np.array([4, 3, 2, 1, 0])
        max_num_templates = 2
        max_cum_prob = 1
        expected_scores = np.array([0.63640865, 0.23412166])
        expected_indices = np.array([4, 3])
        output_scores, output_indices = prioritizer.truncate(
            input_scores,
            input_indices,
            max_num_templates=max_num_templates,
            max_cum_prob=max_cum_prob,
        )
        assert np.allclose(output_scores, expected_scores)
        assert np.array_equal(output_indices, expected_indices)

    def test_truncate_2(self):
        """Test the truncate method"""
        prioritizer = RelevanceTemplatePrioritizer()
        input_scores = np.array(
            [0.63640865, 0.23412166, 0.08612854, 0.03168492, 0.01165623]
        )
        input_indices = np.array([4, 3, 2, 1, 0])
        max_num_templates = 10
        max_cum_prob = 0.96
        expected_scores = np.array([0.63640865, 0.23412166, 0.08612854, 0.03168492])
        expected_indices = np.array([4, 3, 2, 1])
        output_scores, output_indices = prioritizer.truncate(
            input_scores,
            input_indices,
            max_num_templates=max_num_templates,
            max_cum_prob=max_cum_prob,
        )
        assert np.allclose(output_scores, expected_scores)
        assert np.array_equal(output_indices, expected_indices)

    def test_truncate_3(self):
        """Test the truncate method"""
        prioritizer = RelevanceTemplatePrioritizer()
        input_scores = np.array(
            [0.63640865, 0.23412166, 0.08612854, 0.03168492, 0.01165623]
        )
        input_indices = np.array([4, 3, 2, 1, 0])
        max_num_templates = None
        max_cum_prob = None
        expected_scores = np.array(
            [0.63640865, 0.23412166, 0.08612854, 0.03168492, 0.01165623]
        )
        expected_indices = np.array([4, 3, 2, 1, 0])
        output_scores, output_indices = prioritizer.truncate(
            input_scores,
            input_indices,
            max_num_templates=max_num_templates,
            max_cum_prob=max_cum_prob,
        )
        assert np.allclose(output_scores, expected_scores)
        assert np.array_equal(output_indices, expected_indices)


if __name__ == "__main__":
    pytest.main([__file__])
