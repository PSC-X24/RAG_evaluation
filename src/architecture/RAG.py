from datetime import datetime

from src.models import RagDataset, RagDatasetAnswer, RagDatasetAnswers
from src.models.document import SourceDocument

from .Chunking import Chunk, Chunker
from .index_retrieve import IndexerRetriever
from .Inference import Inference

# TODO : add function to save database


class RAG:
    """Abstract base class for RAG: Chunk-Index-Retrieve."""

    Metadata: dict
    chunker: Chunker
    indexer_retriever: IndexerRetriever
    inference: Inference

    def __init__(
        self,
        chunker: Chunker,
        indexer_retriever: IndexerRetriever,
        inference: Inference,
    ):
        self.chunker = chunker
        self.indexer_retriever = indexer_retriever
        self.inference = inference

    def initialize_from_documents(self, documents: list[SourceDocument]):
        """Initialize the RAG system from a list of documents.

        Args:
            documents: The input documents to initialize the RAG system.

        """
        chunked_documents = self.chunker.chunk(documents)
        all_chunks = []
        for chunked_document in chunked_documents:
            all_chunks.extend(chunked_document.chunks)
        self.indexer_retriever.index(all_chunks)

    def initialize_from_serialized_database(self, data: bytes):
        """Initialize the RAG system from a serialized database.

        Args:
            data: The serialized database data.

        """
        self.indexer_retriever.load_database(data)

    def retrieved_chunks_for_prompt(self, prompt: str, top_k: int = 5) -> list[Chunk]:
        """Retrieve chunks for a given prompt.

        Args:
            prompt: The input prompt.
            top_k: The number of top relevant chunks to retrieve.

        """
        return self.indexer_retriever.retrieve(prompt, top_k=top_k)

    def answer_question(self, input_question: str, top_k: int = 5) -> str:
        """Answer a question using the RAG system.

        Args:
            input_question: The input question.

        Returns:
            The answer to the question.

        """
        retrieved_chunks = self.indexer_retriever.retrieve(input_question, top_k=top_k)
        answer = self.inference.infer_from_chunks(input_question, retrieved_chunks)
        return answer

    def retrieve_dataset(self, dataset: RagDataset) -> RagDatasetAnswers:
        """Retrieve answers for all questions in a dataset.

        Args:
            dataset: The RagDataset containing questions to answer.

        Returns:
            RagDatasetAnswers containing answers for all questions in the dataset.

        """
        answers_dict = {}

        for question_id, question in dataset.questions.items():
            # Retrieve chunks for this question
            retrieved_chunks = self.indexer_retriever.retrieve(question.question)

            # Get answer text
            answer_text = self.inference.infer_from_chunks(question.question, retrieved_chunks)

            # Convert chunks to labels (list of strings like "1.2", "1.3")
            retrieved_chunk_labels = []
            for chunk in retrieved_chunks:
                labels = chunk.get_labels()
                retrieved_chunk_labels.extend(labels)

            # Create RagDatasetAnswer
            dataset_answer = RagDatasetAnswer(
                member_of_dataset=dataset.dataset_name,
                question_id=question_id,
                answer=answer_text,
                retrieved_chunks=retrieved_chunk_labels,
                relevant_chunks=question.relevant_chunks,
                k=self.indexer_retriever.top_k,
            )

            answers_dict[question_id] = dataset_answer

        # Create RagDatasetAnswers with timestamp
        return RagDatasetAnswers(
            dataset_name=dataset.dataset_name,
            timestamp=datetime.now().isoformat(),
            answers=answers_dict,
        )
