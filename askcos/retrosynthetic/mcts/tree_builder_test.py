import unittest

import pytest
import rdkit.Chem as Chem

from askcos.retrosynthetic.mcts.tree_builder import MCTS


class DummyHistorian:
    def lookup_smiles(self, *args, **kwargs):
        return {"as_reactant": 0, "as_product": 0}


@pytest.mark.solo
class TestMCTSTreeBuilder(unittest.TestCase):
    """Contains functional tests for the MCTS class."""

    @classmethod
    def setup_class(cls):
        cls.nproc = 2
        cls.mcts = MCTS(nproc=cls.nproc, chemhistorian=DummyHistorian())

    def check_path(self, path, target):
        """Check that a path result has some expected features."""
        assert isinstance(path, dict)

        chem_keys = {
            "id",
            "ppg",
            "children",
            "smiles",
            "is_chemical",
            "as_product",
            "as_reactant",
            "attributes",
            "terminal",
            "properties",
        }
        assert chem_keys == set(path.keys())
        assert path["smiles"] == target
        assert path["is_chemical"]

        rxn = path["children"][0]
        rxn_keys = {
            "id",
            "tforms",
            "tsources",
            "template_score",
            "necessary_reagent",
            "children",
            "num_examples",
            "plausibility",
            "is_reaction",
            "smiles",
            "scscore",
            "rank",
            "rms_molwt",
            "num_rings",
            "precursor_smiles",
            "forward_score",
            "class_num",
            "class_name",
        }
        assert rxn_keys == set(rxn.keys())
        assert target in path["smiles"]
        assert rxn["is_reaction"]

    def test_diphenhydramine(self):
        """Test that MCTS works for diphenhydramine."""
        assert self.mcts

        smiles = "CN(C)CCOC(c1ccccc1)c1ccccc1"
        smiles = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), True)
        paths, status, graph = self.mcts.get_buyable_paths(
            smiles,
            nproc=self.nproc,
            max_chemicals=20,
            max_cum_template_prob=0.995,
            template_count=100,
            termination_logic={"or": ["buyable"]},
            soft_reset=True,  # do not kill workers since there are more tests
            soft_stop=True,  # do not kill workers since there are more tests
        )

        # Check that the number of chemical and reactions is in a reasonable range
        # Use very conservative lower bound to account for non-deterministic behavior
        print(status)
        assert status["total_chemicals"] > 10
        assert status["total_reactions"] > 10
        assert len(paths) > 1

        # Check that the top path result has the expected format
        self.check_path(paths[0], smiles)

    def test_scopolamine(self):
        """Test that MCTS works for scopolamine."""
        assert self.mcts

        smiles = "Cc1ncc([N+](=O)[O-])n1CC(C)O"
        smiles = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), True)
        paths, status, graph = self.mcts.get_buyable_paths(
            smiles,
            nproc=self.nproc,
            max_chemicals=20,
            max_cum_template_prob=0.995,
            template_count=100,
            termination_logic={"or": ["buyable"]},
            soft_reset=True,  # do not kill workers since there are more tests
            soft_stop=True,  # do not kill workers since there are more tests
        )

        # Check that the number of chemical and reactions is in a reasonable range
        # Use very conservative lower bound to account for non-deterministic behavior
        print(status)
        assert status["total_chemicals"] > 10
        assert status["total_reactions"] > 10
        assert len(paths) > 1

        # Check that the top path result has the expected format
        self.check_path(paths[0], smiles)

    def test_random(self):
        """Test that MCTS works for a random compound."""
        assert self.mcts

        smiles = "CCCCCN(CCCCC)CCCC(=O)OCCC"
        smiles = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), True)
        paths, status, graph = self.mcts.get_buyable_paths(
            smiles,
            nproc=self.nproc,
            max_chemicals=20,
            max_cum_template_prob=0.995,
            template_count=100,
            termination_logic={"or": ["buyable"]},
            soft_reset=True,  # do not kill workers since there are more tests
            soft_stop=True,  # do not kill workers since there are more tests
        )

        # Check that the number of chemical and reactions is in a reasonable range
        # Use very conservative lower bound to account for non-deterministic behavior
        print(status)
        assert status["total_chemicals"] > 10
        assert status["total_reactions"] > 10
        assert len(paths) > 1

        # Check that the top path result has the expected format
        self.check_path(paths[0], smiles)

    def test_psilocybin(self):
        """Test that MCTS works for psilocybin."""
        assert self.mcts

        smiles = "CN(C)CCC1=CNC2=C1C(=CC=C2)OP(=O)(O)O"
        smiles = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), True)
        paths, status, graph = self.mcts.get_buyable_paths(
            smiles,
            nproc=self.nproc,
            max_chemicals=20,
            max_cum_template_prob=0.995,
            template_count=100,
            soft_reset=True,  # do not kill workers since there are more tests
            soft_stop=True,  # do not kill workers since there are more tests
        )

        # Check that the number of chemical and reactions is in a reasonable range
        # Use very conservative lower bound to account for non-deterministic behavior
        print(status)
        assert status["total_chemicals"] > 10
        assert status["total_reactions"] > 10
        assert len(paths) > 1

        # Check that the top path result has the expected format
        self.check_path(paths[0], smiles)

    @classmethod
    def teardown_class(cls):
        for p in cls.mcts.workers:
            p.terminate()


if __name__ == "__main__":
    pytest.main([__file__])
