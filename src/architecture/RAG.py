from Chunking import Chunker, DataFile
from IndexRetrieve import IndexerRetriever
from Inference import Inference

# TODO : add function to save database


class RAG:
  """Abstract base class for RAG: Chunk-Index-Retrieve."""

  Metadata: dict
  chunker: Chunker
  indexer_retriever: IndexerRetriever
  inference: Inference

  def __init__(self, chunker: Chunker, indexer_retriever: IndexerRetriever, inference: Inference):
    self.chunker = chunker
    self.indexer_retriever = indexer_retriever
    self.inference = inference

  def initialize_from_documents(self, documents: list[DataFile]):
    """Initializes the RAG system from a list of documents.

    Args:
        documents: The input documents to initialize the RAG system.

    """
    chunks = self.chunker.chunk(documents)
    self.indexer_retriever.index(chunks)

  def initialize_from_serialized_database(self, data: bytes):
    """Initializes the RAG system from a serialized database.

    Args:
        data: The serialized database data.

    """
    self.indexer_retriever.load_database(data)

  def answer_question(self, input_question: str) -> str:
    """Answers a question using the RAG system.

    Args:
        input_question: The input question.

    Returns:
        The answer to the question.

    """
    retrieved_chunks = self.indexer_retriever.retrieve(input_question)
    answer = self.inference.infer_from_chunks(input_question, retrieved_chunks)
    return answer
