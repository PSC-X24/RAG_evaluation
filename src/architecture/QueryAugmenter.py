from abc import ABC, abstractmethod

# Re-export QueryAugmenter for architecture layer compatibility
__all__ = ["QueryAugmenter"]


class QueryAugmenter(ABC):
    """Abstract base class for query augmentation."""

    @abstractmethod
    def augment(self, query: str) -> list[str]:
        """Return a list of augmented queries.

        Args:
            query: The original user query.

        Returns:
            A list of augmented queries (may include the original query).

        """
        pass
