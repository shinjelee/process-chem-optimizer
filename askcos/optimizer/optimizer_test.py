import json
import os

import pytest

from askcos.optimizer.optimizer import ReactionGraphOptimizer
from askcos.utilities.testing import assert_almost_equal

test_data = os.path.join(os.path.dirname(__file__), "test_data")


def test_optimizer():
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

    assert_almost_equal(opt_tree, expected)


if __name__ == "__main__":
    pytest.main([__file__])
