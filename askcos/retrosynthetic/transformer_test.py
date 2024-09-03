import pytest

from askcos.retrosynthetic.transformer import RetroTransformer
from askcos.utilities.buyable.file_pricer import FilePricer as Pricer
from askcos.utilities.testing import assert_almost_equal


class TestTransformer:
    @classmethod
    def setup_class(cls):
        """This is run once before all tests in this class."""
        cls.smiles = "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"
        cls.pricer = Pricer()
        cls.pricer.load()
        cls.precursor_prioritizer = RetroTransformer.load_precursor_prioritizer(
            pricer=cls.pricer
        )
        cls.fast_filter = RetroTransformer.load_fast_filter()
        cls.scscorer = RetroTransformer.load_scscorer(pricer=cls.pricer)
        cls.template_prioritizors = RetroTransformer.load_template_prioritizers(
            ["reaxys"]
        )
        cls.transformer = RetroTransformer(
            load_all=False,
            template_prioritizers=cls.template_prioritizors,
            precursor_prioritizer=cls.precursor_prioritizer,
            fast_filter=cls.fast_filter,
            scscorer=cls.scscorer,
        )
        cls.transformer.load()

        cls.transformer_preload = RetroTransformer(
            load_all=True,
            template_prioritizers=cls.template_prioritizors,
            precursor_prioritizer=cls.precursor_prioritizer,
            fast_filter=cls.fast_filter,
            scscorer=cls.scscorer,
        )
        cls.transformer_preload.load()

    def test_01_get_outcomes(self):
        """Test get_outcomes when not preloading templates."""
        outcomes = self.transformer.get_outcomes(self.smiles, max_num_templates=10)
        precursors = outcomes[0]["smiles_split"]
        expected_precursors = ["CI", "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1"]
        assert precursors == expected_precursors

    def test_02_apply_one_template_by_idx(self):
        """Test apply_on_template_by_idx when not preloading templates."""
        outcomes_result = self.transformer.apply_one_template_by_idx(
            1, self.smiles, 29517, max_num_templates=10
        )
        expected_outcomes = [
            (
                1,
                "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",
                29517,
                [
                    (
                        "CN(C(=O)CCl)c1ccc(Cl)cc1C(=O)c1ccccc1",
                        [
                            0.7373228073120117,
                            0.15163223445415497,
                            0.06506785750389099,
                            0.025693675503134727,
                            0.003610348328948021,
                            0.0028947009705007076,
                            0.002679127501323819,
                            0.0025624753907322884,
                            0.001293168868869543,
                            0.0007659974507987499,
                        ],
                        [1206, 1809, 376, 53238, 13283, 561, 5527, 9781, 52921, 15309],
                        1,
                        [
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                        ],
                    )
                ],
                0.9995821714401245,
                "reaxys",
            )
        ]
        assert_almost_equal(outcomes_result, expected_outcomes)

    def test_03_get_outcomes_load_all(self):
        """Test get_outcomes when preloading templates."""
        outcomes = self.transformer_preload.get_outcomes(
            self.smiles, max_num_templates=10
        )
        precursors = outcomes[0]["smiles_split"]
        expected_precursors = ["CI", "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1"]
        assert precursors == expected_precursors

    def test_04_apply_one_template_by_idx_load_all(self):
        """Test apply_on_template_by_idx when preloading templates."""
        outcomes_result = self.transformer_preload.apply_one_template_by_idx(
            1, self.smiles, 29517, max_num_templates=10
        )
        expected_outcomes = [
            (
                1,
                "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",
                29517,
                [
                    (
                        "CN(C(=O)CCl)c1ccc(Cl)cc1C(=O)c1ccccc1",
                        [
                            0.7373228073120117,
                            0.15163223445415497,
                            0.06506785750389099,
                            0.025693675503134727,
                            0.003610348328948021,
                            0.0028947009705007076,
                            0.002679127501323819,
                            0.0025624753907322884,
                            0.001293168868869543,
                            0.0007659974507987499,
                        ],
                        [1206, 1809, 376, 53238, 13283, 561, 5527, 9781, 52921, 15309],
                        1,
                        [
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                            "reaxys",
                        ],
                    )
                ],
                0.9995821714401245,
                "reaxys",
            )
        ]
        assert_almost_equal(outcomes_result, expected_outcomes)

    def test_get_outcomes_banned_chemical(self):
        """Test get_outcomes with a banned chemical."""
        banned_chemicals = ["O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1"]
        outcomes = self.transformer.get_outcomes(
            self.smiles, max_num_templates=10, banned_chemicals=banned_chemicals
        )
        assert len(outcomes) == 6
        precursors = outcomes[0]["smiles_split"]
        expected_precursors = ["CN(C(=O)CCl)c1ccc(Cl)cc1C(=O)c1ccccc1"]
        assert precursors == expected_precursors

    def test_get_outcomes_banned_reaction(self):
        """Test get_outcomes with a banned reaction."""
        banned_reactions = [
            "CI.O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1>>CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"
        ]
        outcomes = self.transformer.get_outcomes(
            self.smiles, max_num_templates=10, banned_reactions=banned_reactions
        )
        assert len(outcomes) == 7
        precursors = outcomes[0]["smiles_split"]
        expected_precursors = ["COS(=O)(=O)OC", "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1"]
        assert precursors == expected_precursors


if __name__ == "__main__":
    pytest.main([__file__])
