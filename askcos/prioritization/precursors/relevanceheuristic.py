import numpy as np
import rdkit.Chem as Chem

from askcos.prioritization.prioritizer import Prioritizer
from askcos.utilities.buyable.file_pricer import FilePricer as Pricer

heuristic_precursor_prioritizer_loc = "relevanceheuristic_precursor_prioritizer"


class RelevanceHeuristicPrecursorPrioritizer(Prioritizer):
    """A precursor Prioritizer that uses a heuristic and template relevance.

    Attributes:
        pricer (Pricer or None): Used to look up chemical prices.
    """

    def __init__(self, pricer=None):
        """Initializes RelevanceHeuristicPrecursorPrioritizer."""
        self.pricer = pricer
        if self.pricer is None:
            self.load_model()

    def reorder_precursors(self, precursors):
        """Reorder a list of precursors by their newly computed combined relevance heuristic score

        Args:
            precursors (list of dict)

        Returns:
            list: reordered list of precursor dictionaries with new 'score' and 'rank' keys
        """
        for p in precursors:
            p["score"] = self.get_priority(p)

        results = sorted(precursors, key=lambda x: x["score"], reverse=True)

        for rank, p in enumerate(results, start=1):
            p["rank"] = rank

        return results

    def get_priority(self, precursor, **kwargs):
        """Gets priority of given precursor based on heuristic and relevance.

        Args:
            precursor (dict): Precursor to calculate priority of.
            **kwargs: Unused.

        Returns:
            float: Priority score of precursor.
        """
        necessary_reagent_atoms = precursor["necessary_reagent"].count("[") / 2.0
        scores = []
        for smiles in precursor["smiles_split"]:
            ppg = self.pricer.get_price(smiles, canonicalize=False)
            # If buyable, basically free
            if ppg:
                scores.append(-ppg / 1000.0)
                continue

            # Else, use heuristic
            mol = Chem.MolFromSmiles(smiles)
            total_atoms = mol.GetNumHeavyAtoms()
            ring_bonds = sum([b.IsInRing() - b.GetIsAromatic() for b in mol.GetBonds()])
            chiral_centers = len(Chem.FindMolChiralCenters(mol))

            scores.append(
                -2.00 * np.power(total_atoms, 1.5)
                - 1.00 * np.power(ring_bonds, 1.5)
                - 2.00 * np.power(chiral_centers, 2.0)
            )

        sco = np.sum(scores) - 4.00 * np.power(necessary_reagent_atoms, 2.0)
        return sco / precursor["template_score"]

    def load_model(self):
        """Loads the Pricer used in the heuristic priority scoring."""
        self.pricer = Pricer()
        self.pricer.load()
