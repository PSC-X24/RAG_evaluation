from abc import ABC, abstractmethod

from numpy import array

# TODO : Define a good base for DataFile type
# TODO : Define a good base for "metadata" dict


class DataFile(ABC):
  """Abstract base class for data."""

  filename: str
  metadata: dict


class Chunk(ABC):
  """Abstract base class for a data chunk."""

  content: str
  metadata: dict

  def get_content(self) -> str:
    """Returns the content of the chunk."""
    return self.content


class Chunker(ABC):
  """Abstract base class for chunking data."""

  @abstractmethod
  def chunk(self, data: list[DataFile]) -> list[Chunk]:
    """Splits the input data into chunks.

    Args:
        data: The input data to be chunked.

    """
    pass
