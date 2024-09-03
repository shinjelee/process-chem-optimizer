import pytest

from askcos.retrosynthetic.mcts.v2.tree_builder import MCTS


class DummyHistorian:
    def lookup_smiles(self, *args, **kwargs):
        return {"as_reactant": 0, "as_product": 0}


class TestMCTS:
    """Contains functional tests for the MCTS class."""

    @classmethod
    def setup_class(cls):
        """This method is run once before all tests in this class."""
        cls.mcts = MCTS(chemhistorian=DummyHistorian())
        cls.target = "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"

    def teardown_method(self):
        """This method is run after every test in this class."""
        self.mcts.clear()  # Clear tree
        self.mcts.set_options()  # Reset options to default

    def test_is_terminal_1(self):
        """Test that the is_terminal method works."""
        options = {
            "max_ppg": None,
        }
        self.mcts.set_options(**options)
        assert not self.mcts.is_terminal("C")

    def test_is_terminal_2(self):
        """Test that the is_terminal method works."""
        options = {"max_ppg": 10, "termination_logic": {"or": ["max_ppg"]}}
        self.mcts.set_options(**options)
        assert self.mcts.is_terminal("C", 1)
        assert not self.mcts.is_terminal("C", 12)
        assert not self.mcts.is_terminal("C")

    def test_is_terminal_3(self):
        """Test that the is_terminal method works."""
        options = {"max_scscore": 2, "termination_logic": {"or": ["max_scscore"]}}
        self.mcts.set_options(**options)
        assert self.mcts.is_terminal("Brc1ccccc1")
        assert not self.mcts.is_terminal("CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21")

    def test_is_terminal_4(self):
        """Test that the is_terminal method works."""
        options = {
            "max_elements": {"C": 2, "N": 2},
            "termination_logic": {"or": ["max_elements"]},
        }
        self.mcts.set_options(**options)
        assert self.mcts.is_terminal("C")
        assert self.mcts.is_terminal("NCCN")
        assert not self.mcts.is_terminal("CCCN")
        assert not self.mcts.is_terminal("NC(N)CN")
        assert not self.mcts.is_terminal("NCC(N)CN")

    def test_is_terminal_5(self):
        """Test that the is_terminal method works."""
        options = {
            "min_history": {"as_reactant": 10, "as_product": 10},
            "termination_logic": {"or": ["min_history"]},
        }
        self.mcts.set_options(**options)
        assert self.mcts.is_terminal("C", hist={"as_reactant": 12, "as_product": 12})
        assert self.mcts.is_terminal("C", hist={"as_reactant": 12, "as_product": 0})
        assert self.mcts.is_terminal("C", hist={"as_reactant": 0, "as_product": 12})
        assert not self.mcts.is_terminal("C", hist={"as_reactant": 0, "as_product": 0})
        assert not self.mcts.is_terminal("C")

    def test_is_terminal_6(self):
        """Test that the is_terminal method works."""
        options = {
            "max_ppg": 10,
            "min_history": {"as_reactant": 10, "as_product": 10},
            "termination_logic": {"and": ["max_ppg", "min_history"]},
        }
        self.mcts.set_options(**options)
        assert self.mcts.is_terminal(
            "C", ppg=1, hist={"as_reactant": 12, "as_product": 12}
        )
        assert not self.mcts.is_terminal(
            "C", ppg=12, hist={"as_reactant": 12, "as_product": 12}
        )
        assert not self.mcts.is_terminal(
            "C", ppg=1, hist={"as_reactant": 0, "as_product": 0}
        )
        assert not self.mcts.is_terminal(
            "C", ppg=12, hist={"as_reactant": 0, "as_product": 0}
        )

    def test_is_terminal_7(self):
        """Test that the is_terminal method works."""
        options = {
            "max_ppg": 10,
            "min_history": {"as_reactant": 10, "as_product": 10},
            "termination_logic": {"and": ["max_ppg"], "or": ["min_history"]},
        }
        self.mcts.set_options(**options)
        assert self.mcts.is_terminal(
            "C", ppg=1, hist={"as_reactant": 12, "as_product": 12}
        )
        assert self.mcts.is_terminal(
            "C", ppg=12, hist={"as_reactant": 12, "as_product": 12}
        )
        assert self.mcts.is_terminal(
            "C", ppg=1, hist={"as_reactant": 0, "as_product": 0}
        )
        assert not self.mcts.is_terminal(
            "C", ppg=12, hist={"as_reactant": 0, "as_product": 0}
        )

    def test_is_terminal_8(self):
        """Test that the is_terminal method works."""
        options = {
            "max_ppg": 10,
            "max_elements": {"C": 2, "N": 2},
            "min_history": {"as_reactant": 10, "as_product": 10},
            "termination_logic": {
                "and": ["max_ppg", "max_elements"],
                "or": ["min_history"],
            },
        }
        self.mcts.set_options(**options)
        assert self.mcts.is_terminal(
            "C", ppg=1, hist={"as_reactant": 12, "as_product": 12}
        )
        assert self.mcts.is_terminal(
            "C", ppg=1, hist={"as_reactant": 0, "as_product": 0}
        )
        assert self.mcts.is_terminal(
            "NCC(N)CN", ppg=1, hist={"as_reactant": 12, "as_product": 12}
        )
        assert self.mcts.is_terminal(
            "C", ppg=12, hist={"as_reactant": 12, "as_product": 12}
        )
        assert self.mcts.is_terminal(
            "NCC(N)CN", ppg=12, hist={"as_reactant": 12, "as_product": 12}
        )
        assert not self.mcts.is_terminal(
            "NCC(N)CN", ppg=12, hist={"as_reactant": 0, "as_product": 0}
        )

    def test_initialize(self):
        """Test that the _initialize method works."""
        self.mcts._initialize(self.target)
        assert self.mcts.target == self.target
        assert self.target in self.mcts.chemicals
        assert self.target in self.mcts.tree

        node_data = self.mcts.tree.nodes[self.target]
        assert isinstance(node_data, dict)
        assert not node_data["terminal"]
        assert not node_data["done"]

    def test_create_chemical_node(self):
        """Test that the create_chemical_node method works."""
        options = {"termination_logic": {"or": ["buyable"]}}
        self.mcts.set_options(**options)
        self.mcts.create_chemical_node(self.target)
        assert self.target in self.mcts.chemicals
        assert self.target in self.mcts.tree

        node_data = self.mcts.tree.nodes[self.target]
        assert isinstance(node_data, dict)
        assert node_data["est_value"] == 1
        assert node_data["explored"] == []
        assert node_data["min_depth"] is None
        assert node_data["purchase_price"] == 30
        assert isinstance(node_data["templates"], dict)
        assert len(node_data["templates"]) == 79
        assert node_data["terminal"]
        assert node_data["type"] == "chemical"
        assert node_data["visit_count"] == 1
        assert node_data["done"]

    def test_create_reaction_node(self):
        """Test that the create_reaction_node method works."""
        rxn = "BrBr.c1ccccc1>>Brc1ccccc1"
        self.mcts.create_reaction_node(rxn, (42, "reaxys"), 0.5, 0.9)
        assert rxn in self.mcts.reactions
        assert rxn in self.mcts.tree

        node_data = self.mcts.tree.nodes[rxn]
        assert isinstance(node_data, dict)
        assert node_data["est_value"] == 0
        assert node_data["plausibility"] == 0.9
        assert node_data["template_score"] == 0.5
        assert node_data["templates"] == [(42, "reaxys")]
        assert node_data["type"] == "reaction"
        assert node_data["visit_count"] == 1

    def test_get_precursors(self):
        """Test that the _get_precursors method works."""
        chem = self.target
        template = (5527, "reaxys")
        precursors = self.mcts._get_precursors(chem, template)
        expected_precursors = [["COS(=O)(=O)OC", "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1"]]
        assert precursors == expected_precursors

    def test_process_precursors(self):
        """Test that the _process_precursors method works."""
        chem = self.target
        self.mcts.create_chemical_node(chem)
        template = (5527, "reaxys")
        c1 = "COS(=O)(=O)OC"
        c2 = "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1"
        precursors = [[c1, c2]]

        self.mcts._process_precursors(chem, template, precursors)

        assert len(self.mcts.tree) == 4

        # Check chemical nodes
        assert len(self.mcts.chemicals) == 3

        assert c1 in self.mcts.chemicals
        node_data = self.mcts.tree.nodes[c1]
        assert isinstance(node_data["templates"], dict)
        assert node_data["purchase_price"] == 1

        assert c2 in self.mcts.chemicals
        node_data = self.mcts.tree.nodes[c2]
        assert isinstance(node_data["templates"], dict)
        assert node_data["purchase_price"] == 26

        # Check reaction nodes
        assert len(self.mcts.reactions) == 1
        rxn = ".".join(precursors[0]) + ">>" + self.target
        assert rxn in self.mcts.reactions
        node_data = self.mcts.tree.nodes[rxn]

        assert node_data["plausibility"] == pytest.approx(0.99978, abs=0.001)
        assert node_data["template_score"] == pytest.approx(0.13412, abs=0.001)
        assert node_data["templates"] == [template]

        # Check connectivity
        assert len(self.mcts.tree.edges) == 3
        assert self.mcts.tree.has_edge(chem, rxn)
        assert self.mcts.tree.has_edge(rxn, c1)
        assert self.mcts.tree.has_edge(rxn, c2)

    def test_rollout(self):
        """Test that the _rollout method works."""
        self.mcts._initialize(self.target)

        self.mcts._rollout()
        assert self.mcts.tree.nodes[self.target]["visit_count"] == 2
        assert len(self.mcts.chemicals) == 2
        assert len(self.mcts.reactions) == 1

        self.mcts._rollout()
        assert self.mcts.tree.nodes[self.target]["visit_count"] == 3
        assert len(self.mcts.chemicals) == 4
        assert len(self.mcts.reactions) == 2

    def test_build_tree(self):
        """Test that the build_tree method works."""
        self.mcts.build_tree(
            self.target,
            max_chemicals=10,  # Expand until 10 chemicals have been explored
        )

        assert len(self.mcts.chemicals) == 10
        assert len(self.mcts.reactions) == 7


if __name__ == "__main__":
    pytest.main([__file__])
