from abc import ABC, abstractmethod

from .chunking import Chunk


class Database(ABC):
    """Abstract base class for a database."""

    @abstractmethod
    def serialize(self) -> bytes:
        """Serialize the database to a savable binary format."""
        pass

    @abstractmethod
    def deserialize(self, data: bytes):
        """Deserialize the database from a binary format."""
        pass


class IndexerRetriever(ABC):
    """Abstract base class for indexing and retrieving data."""

    database: Database
    top_k: int

    def __init__(self, database: Database, top_k: int = 5):
        self.database = database
        self.top_k = top_k

    @abstractmethod
    def index(self, chunks: list[Chunk], overlap: int):
        """Add the input chunks into its own database.

        Args:
            chunks: The input chunks to be indexed.
            overlap: The overlap between chunks in characters.

        """
        pass

    def load_database(self, data: bytes):
        """Load the database from serialized data.

        Args:
            data: The serialized database data.

        """
        self.database.deserialize(data)

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[Chunk]:
        """Retrieve in its database according to user query.

        Args:
            query: The query to retrieve data.
            top_k: The number of top relevant chunks to retrieve.

        """
        pass
