from abc import ABC, abstractmethod


class ContextRecommender(ABC):
    """Interface for context recommender classes."""

    @abstractmethod
    def get_n_conditions(self, *args, **kwargs):
        """Returns top n reaction conditions recommendations."""
        raise NotImplementedError
