from datetime import datetime

from src.core.models import RagDataset, RagDatasetAnswer, RagDatasetAnswers, SourceDocument

from .chunking import Chunk, Chunker
from .index_retrieve import IndexerRetriever
from .inference import Inference
from .query_augmenter import QueryAugmenter


class RAG:
    """Abstract base class for RAG: Chunk-Index-Retrieve."""

    Metadata: dict
    chunker: Chunker
    indexer_retriever: IndexerRetriever
    inference: Inference
    query_augmenter: QueryAugmenter | None

    def __init__(
        self,
        chunker: Chunker,
        indexer_retriever: IndexerRetriever,
        inference: Inference,
        query_augmenter: QueryAugmenter | None = None,
        *,
        show_pbar: bool = True,
    ):
        self.chunker = chunker
        self.indexer_retriever = indexer_retriever
        self.inference = inference
        self.query_augmenter = query_augmenter
        self.show_pbar = show_pbar

    def augment_queries(self, query: str) -> list[str]:
        """Augment the input query by generating variations if a query augmenter is available.

        This method takes a single query and optionally generates alternative query formulations
        using the configured query augmenter. It ensures the original query is always included
        and eliminates duplicates while preserving order.

        Args:
            query (str): The input query to augment.

        Returns:
            list[str]: A list of queries containing the original query and any augmented variants.
                      - If no query_augmenter is configured, returns the original query in a list.
                      - If augmentation fails or produces no results, returns the original query.
                      - Filters out empty or whitespace-only queries.
                      - Removes duplicate queries while preserving insertion order.
                      - Always includes the original query as the first element.

        Example:
            >>> rag.augment_queries("What is RAG?")
            ["What is RAG?", "Explain RAG", "What does RAG mean?"]

        """
        if self.query_augmenter is None:
            return [query]
        augmented = self.query_augmenter.augment(query)
        if not augmented:
            return [query]
        # Ensure original query is included and order-preserving
        seen = set()
        ordered: list[str] = []
        for q in [query, *augmented]:
            if not q or not q.strip():
                continue
            if q not in seen:
                seen.add(q)
                ordered.append(q)
        return ordered or [query]

    def retrieve_query(self, query: str, top_k: int = 5) -> list[Chunk]:
        """Retrieve chunks for a single query.

        Args:
            query (str): The input query to retrieve chunks for.
            top_k (int, optional): The number of top chunks to retrieve. Defaults to 5.

        Returns:
            list[Chunk]: A list of retrieved chunks for the given query.

        """
        try:
            return self.indexer_retriever.retrieve(query, top_k=top_k)
        except TypeError:
            return self.indexer_retriever.retrieve(query)

    @staticmethod
    def chunk_key(chunk: Chunk) -> tuple:
        """Generate a unique key for a chunk based on its content and metadata.

        Args:
            chunk (Chunk): The chunk for which to generate the key.

        Returns:
            tuple: A unique key representing the chunk based on its content and metadata.

        """
        return (
            chunk.get_content(),
            getattr(chunk, "document_id", None),
            tuple(getattr(chunk, "page_span", []) or []),
        )

    def retrieve_with_queries(self, queries: list[str], top_k: int = 5) -> list[Chunk]:
        """Retrieve chunks for multiple queries.

        Args:
            queries (list[str]): The list of queries to retrieve chunks for.
            top_k (int, optional): The number of top chunks to retrieve for each query. Defaults to 5.

        Returns:
            list[Chunk]: A merged list of retrieved chunks for all queries, with duplicates removed.

        """
        merged: list[Chunk] = []
        seen = set()
        for q in queries:
            for chunk in self.retrieve_query(q, top_k=top_k):
                key = self.chunk_key(chunk)
                if key in seen:
                    continue
                seen.add(key)
                merged.append(chunk)
        return merged

    def initialize_from_documents(self, documents: list[SourceDocument], **kwargs):
        """Initialize the RAG system from a list of documents.

        Args:
            documents: The input documents to initialize the RAG system.

        """
        chunked_documents = self.chunker.chunk(documents)
        all_chunks = []
        for chunked_document in chunked_documents:
            all_chunks.extend(chunked_document.chunks)
        self.indexer_retriever.index(all_chunks, self.chunker.overlap(), **kwargs)

    def initialize_from_dataset(
        self,
        dataset: RagDataset,
        *,
        refresh_cache: bool = False,
        reference_resolver=None,
        proposition_extractor=None,
        use_legacy_pdf_parser: bool = False,
        verbose: bool = True,
        **kwargs,
    ):
        """Initialize the RAG system directly from a dataset instance.

        This convenience method loads source documents via the dataset object,
        then delegates to ``initialize_from_documents``.
        """
        documents = dataset.load_documents(
            refresh_cache=refresh_cache,
            reference_resolver=reference_resolver,
            proposition_extractor=proposition_extractor,
            use_legacy_pdf_parser=use_legacy_pdf_parser,
            verbose=verbose,
        )
        self.initialize_from_documents(documents, **kwargs)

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
        queries = self.augment_queries(prompt)
        return self.retrieve_with_queries(queries, top_k=top_k)

    def answer_question(self, input_question: str, top_k: int = 5) -> str:
        """Answer a question using the RAG system.

        Args:
            input_question: The input question.

        Returns:
            The answer to the question.

        """
        queries = self.augment_queries(input_question)
        retrieved_chunks = self.retrieve_with_queries(queries, top_k=top_k)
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
            queries = self.augment_queries(question.question)
            retrieved_chunks = self.retrieve_with_queries(queries, top_k=self.indexer_retriever.top_k)

            # Get answer text
            answer_text = self.inference.infer_from_chunks(question.question, retrieved_chunks)

            # Convert chunks to labels (list of strings like "1.2", "1.3") and capture content with 1:1 alignment
            retrieved_chunk_labels = []
            retrieved_chunk_contents = []
            for chunk in retrieved_chunks:
                labels = chunk.get_labels()
                if labels:
                    retrieved_chunk_labels.append(labels[0])  # One label per chunk (1:1 alignment with content)
                    retrieved_chunk_contents.append(chunk.get_content())  # Capture actual chunk text

            # Create RagDatasetAnswer
            dataset_answer = RagDatasetAnswer(
                member_of_dataset=dataset.dataset_name,
                question_id=question_id,
                answer=answer_text,
                retrieved_chunks=retrieved_chunk_labels,
                retrieved_chunks_content=retrieved_chunk_contents,  # Store content for LLM evaluation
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
