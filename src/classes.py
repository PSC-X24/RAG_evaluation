#!/usr/bin/env python3
from typing import Any

try:
    from typing import override  # type: ignore[attr-defined]
except ImportError:

    def override(func):
        """Fallback decorator when typing.override is unavailable."""
        return func


import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime

import langchain_core.documents
from pydantic import BaseModel


class RateLimiter:
    """Simple rate limiter for API calls."""

    def __init__(self, max_calls_per_second: float = 1.0):
        """Initialize rate limiter.

        Args:
            max_calls_per_second: Maximum number of API calls allowed per second

        """
        self.max_calls_per_second = max_calls_per_second
        self.last_call_time = 0
        self.lock = threading.Lock()

    def wait_if_needed(self):
        """Wait if necessary to respect rate limits."""
        with self.lock:
            current_time = time.time()
            time_since_last_call = current_time - self.last_call_time
            min_interval = 1.0 / self.max_calls_per_second

            if time_since_last_call < min_interval:
                sleep_time = min_interval - time_since_last_call
                time.sleep(sleep_time)

            self.last_call_time = time.time()


class Scores(BaseModel):
    """Scores for retrieval metrics."""

    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    ndcg: float | None = None
    mrr: float | None = None
    map: float | None = None
    hit_rate: float | None = None
    r_precision: float | None = None


###########################################################
############# Question Answer objects #####################
###########################################################
class RagAnswer(BaseModel):
    """Elementary RAG answer to a question."""

    answer: str  # raw answer
    retrieved_chunks: list[
        str
    ]  # chunks retrieved by a RAG pipeline for a given question
    k: int | None = (
        None  # number of chunks that were supposed to be retrieved (top_k parameter)
    )
    scores: Scores | None = None  # optional retrieval metrics scores

    def __str__(self) -> str:
        out = f"Answer: {self.answer}\n"
        # Display retrieved chunks in original order (preserves ranking for metrics)
        out += f"Retrieved Chunks: {' '.join(self.retrieved_chunks)}"
        return out

    def __repr__(self) -> str:
        return (
            f"RagAnswer(answer={self.answer}, retrieved_chunks={self.retrieved_chunks})"
        )

    def to_json(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "answer": self.answer,
            "retrieved_chunks": self.retrieved_chunks,
            "k": self.k,
            "scores": self.scores.model_dump() if self.scores else None,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RagAnswer":
        """Create from JSON-serializable dictionary."""
        scores_data = data.get("scores")
        scores = Scores(**scores_data) if scores_data else None

        return cls(
            answer=data["answer"],
            retrieved_chunks=data["retrieved_chunks"],
            k=data.get("k", None),  # Default to None if k not present
            scores=scores,
        )


class RagQuestion(BaseModel):
    """Elementary RAG question."""

    question: str

    def __str__(self) -> str:
        out = f"Question: {self.question}"
        return out

    def __repr__(self) -> str:
        return f"RagQuestion(question={self.question})"

    def to_json(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {"question": self.question}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RagQuestion":
        """Create from JSON-serializable dictionary."""
        return cls(question=data["question"])


###########################################################
################### Dataset objects #######################
###########################################################


################## Dataset Questions ######################
class ValidationScores(BaseModel):
    """Scores from 1 to 10 given to a generated question to assess its quality.

    Attributes:
        question_clarity: How clear, neutral, and unambiguous is the question?
        chunk_relevance: Does the provided context chunk contain enough information to fully answer the question?
        answer_accuracy: Is the generated answer factually correct according to the context chunk?
        overall_quality: Your holistic score considering all of the above.

    """

    overall_quality: int
    question_clarity: int
    chunk_relevance: int
    answer_accuracy: int
    rationale: str  # generated rationale for the given scores
    reviewed_by_human: bool  # should be true if created by humans, and false otherwise unless humans verified every question

    def to_json(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "overall_quality": self.overall_quality,
            "question_clarity": self.question_clarity,
            "chunk_relevance": self.chunk_relevance,
            "answer_accuracy": self.answer_accuracy,
            "rationale": self.rationale,
            "reviewed_by_human": self.reviewed_by_human,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "ValidationScores":
        """Create from JSON-serializable dictionary."""
        return cls(
            overall_quality=data["overall_quality"],
            question_clarity=data["question_clarity"],
            chunk_relevance=data["chunk_relevance"],
            answer_accuracy=data["answer_accuracy"],
            rationale=data["rationale"],
            reviewed_by_human=data["reviewed_by_human"],
        )


class RagDatasetQuestion(RagQuestion):
    """A single question from a dataset."""

    member_of_dataset: str  # which dataset this questions is from
    id: str  # unique id given to the question
    context: str  # context that was used to generate the question
    question: str  # question generated from context
    answer: str  # expected answer to the question based on the context
    relevant_chunks: list[
        str
    ]  # list of the relevant chunks expected to be retrieved for that question.
    validation_scores: ValidationScores

    def to_json(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "member_of_dataset": self.member_of_dataset,
            "id": self.id,
            "context": self.context,
            "question": self.question,
            "answer": self.answer,
            "relevant_chunks": self.relevant_chunks,
            "validation_scores": self.validation_scores.to_json(),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RagDatasetQuestion":
        """Create from JSON-serializable dictionary."""
        return cls(
            member_of_dataset=data["member_of_dataset"],
            id=data["id"],
            context=data["context"],
            question=data["question"],
            answer=data["answer"],
            relevant_chunks=data["relevant_chunks"],
            validation_scores=ValidationScores.from_json(data["validation_scores"]),
        )


################### Dataset Answers #######################
class RagDatasetAnswer(RagAnswer):
    """Answer to a question from a specific dataset."""

    member_of_dataset: str  # which dataset this answer is from
    question_id: str  # the id of the question that was asked
    answer: str  # answer to the question_id from dataset
    retrieved_chunks: list[str]  # the chunks retrieved from a RAG
    relevant_chunks: list[
        str
    ] = []  # expected relevant chunks for this question (from dataset)

    def to_json(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "member_of_dataset": self.member_of_dataset,
            "question_id": self.question_id,
            "answer": self.answer,
            "retrieved_chunks": self.retrieved_chunks,
            "relevant_chunks": self.relevant_chunks,
            "k": self.k,
            "scores": self.scores.model_dump() if self.scores else None,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RagDatasetAnswer":
        """Create from JSON-serializable dictionary."""
        scores_data = data.get("scores")
        scores = Scores(**scores_data) if scores_data else None

        return cls(
            member_of_dataset=data["member_of_dataset"],
            question_id=data["question_id"],
            answer=data["answer"],
            retrieved_chunks=data["retrieved_chunks"],
            relevant_chunks=data.get("relevant_chunks", []),
            k=data.get("k", None),  # Default to None if k not present
            scores=scores,
        )


class RagDatasetAnswers(BaseModel):
    """RAG pipeline answers to the questions of a given dataset."""

    dataset_name: str  # Name of the dataset the answers are from
    timestamp: str  # When was the answer created
    answers: dict[str, RagDatasetAnswer]

    def to_json(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "timestamp": self.timestamp,
            "answers": {qid: answer.to_json() for qid, answer in self.answers.items()},
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RagDatasetAnswers":
        """Create from JSON-serializable dictionary."""
        return cls(
            dataset_name=data["dataset_name"],
            timestamp=data["timestamp"],
            answers={
                qid: RagDatasetAnswer.from_json(answer_data)
                for qid, answer_data in data["answers"].items()
            },
        )


class RagDatasetResults(BaseModel):
    """Results of a RAG pipeline on multiple datasets."""

    rag_name: str  # name of the rag system
    version: str  # version of the rag system
    creation_date: str  # when were the results first created
    last_update: str  # when were the results last updated
    datasets: dict[str, RagDatasetAnswers]  # the datasets the rag was evaluated on

    def to_json(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "rag_name": self.rag_name,
            "version": self.version,
            "creation_date": self.creation_date,
            "last_update": self.last_update,
            "datasets": {
                dataset_name: dataset_answers.to_json()
                for dataset_name, dataset_answers in self.datasets.items()
            },
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RagDatasetResults":
        """Create from JSON-serializable dictionary."""
        return cls(
            rag_name=data["rag_name"],
            version=data["version"],
            creation_date=data["creation_date"],
            last_update=data["last_update"],
            datasets={
                dataset_name: RagDatasetAnswers.from_json(dataset_data)
                for dataset_name, dataset_data in data["datasets"].items()
            },
        )


#################### Dataset Object #######################
class RagDataset(BaseModel):
    """Dataset to evaluate a RAG pipeline.

    Attributes:
        dataset_name (str): Name of the dataset.
        version (str): Version of the dataset.
        description (str): Description of the dataset.
        creation_date (str): Date that the dataset was created.
        created_by (str): AI or Human.
        reviewed_by_human (bool): True if created or reviewed by humans.
        total_questions (int): Number of questions present in the dataset.
        questions (Dict[str, RagDatasetQuestion]): The questions in the dataset.

    """

    dataset_name: str  # name of the dataset
    version: str  # version of the dataset
    description: str  # description of the dataset
    creation_date: str  # date that the dataset was created
    created_by: str  # AI or Human
    reviewed_by_human: bool  # should be true if created by humans, and false otherwise unless humans verified every question
    total_questions: int  # number of questions present in the dataset
    questions: dict[str, "RagDatasetQuestion"]  # the questions in the dataset
    lang: str = "en"  # language of the dataset

    def sample_question(self, k: int = 1) -> list["RagDatasetQuestion"]:
        """Return a random sample of k different questions.

        Args:
            k (int): Number of questions to sample.

        Returns:
            List[RagDatasetQuestion]: List of randomly sampled questions.

        """
        import random

        idx = random.sample(list(self.questions.keys()), k=k)
        return [self.questions[qid] for qid in idx]

    def get_question(
        self, question_id: str, default: RagDatasetQuestion | None = None
    ) -> "RagDatasetQuestion":
        """Retrieve a question by its ID using the .get() method.

        Args:
            question_id (str): The ID of the question to retrieve.
            default (Any): The default value to return if question not found.

        Returns:
            RagDatasetQuestion: The question object if found, else default.

        """
        question = self.questions.get(question_id, default)
        if question is None:
            raise ValueError(f"Question ID '{question_id}' not found in dataset.")
        return question

    def to_json(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "version": self.version,
            "description": self.description,
            "creation_date": self.creation_date,
            "created_by": self.created_by,
            "reviewed_by_human": self.reviewed_by_human,
            "total_questions": self.total_questions,
            "lang": self.lang,
            "questions": {
                qid: question.to_json() for qid, question in self.questions.items()
            },
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RagDataset":
        """Create from JSON-serializable dictionary."""
        return cls(
            dataset_name=data["dataset_name"],
            version=data["version"],
            description=data["description"],
            creation_date=data["creation_date"],
            created_by=data["created_by"],
            reviewed_by_human=data["reviewed_by_human"],
            total_questions=data["total_questions"],
            lang=data.get("lang", "en"),
            questions={
                qid: RagDatasetQuestion.from_json(question_data)
                for qid, question_data in data["questions"].items()
            },
        )


###########################################################
# Document objects
###########################################################
class Document(BaseModel):
    """Represents a source document with metadata and content."""

    id: int  # Document ID from index.csv
    title: str  # Document title/filename from index.csv
    extension: str  # File extension from index.csv
    complete_content: str
    description: str
    labels: list[str]
    pages_content: list[str] = []
    language: str = "ENG"
    created_ts: datetime | None = datetime.now()
    modified_ts: datetime | None = datetime.now()

    def cast_to_langchain(self):
        """Casts a Document class object into a langchain.Document object."""
        document = langchain_core.documents.Document(
            page_content=self.complete_content,
            metadata={"id": self.id, "context": self.description, "title": self.title},
        )

        return document


class DocumentChunk(BaseModel):
    """Represents a chunk of text from a document with page tracking.

    Attributes:
        id: Unique identifier for the chunk (integer, e.g., 0, 1, 2).
        document_id: The document ID from index.csv (e.g., 1, 2, 3).
        document_title: The document title from index.csv (e.g., "2023_Q1_INTC").
        type: Type of chunk (e.g., 'text', 'table').
        text_content: The text content of the chunk.
        context_description: Human-readable description of the chunk context.
        page_numbers: List of page numbers this chunk covers.
        created_ts: Timestamp when the chunk was created (ISO format string).
        modified_ts: Timestamp when the chunk was last modified (ISO format string).

    """

    id: int | str
    document_id: int
    document_title: str
    type: str
    text_content: str = ""
    context_description: dict | str | None = None
    page_numbers: list[int] | None = None  # Track which pages this chunk covers
    created_ts: str | None = None
    modified_ts: str | None = None

    def __init__(self, **data):
        super().__init__(**data)
        # Set timestamps as ISO format strings if not provided
        if self.created_ts is None:
            self.created_ts = datetime.now().isoformat()
        if self.modified_ts is None:
            self.modified_ts = datetime.now().isoformat()

    def get_labels(self) -> list[str]:
        """Return the labels of a chunk: list containing document_id.page_number for every page_number it is.

        Example: ["1.2", "6.6"] or ["5.0"] if no page number.
        """
        if self.page_numbers:
            return [
                f"{self.document_id}.{page_nb}" for page_nb in sorted(self.page_numbers)
            ]
        return [
            f"{self.document_id}.0"
        ]  # page 0 by default, representing the whole document

    def chunk_document(self, document: Document) -> list:
        """Chunks a Document class object given the chunk_size and chunk_overlap arguments."""
        try:
            res = [
                DocumentChunk(
                    id=f"{document.id}.{i + 1}",  # Doc_id.Page format for evaluation
                    document_id=document.id,
                    document_title=document.title,
                    type="text",
                    text_content=page,
                    context_description={"Page": i + 1, "doc": document.id},
                )
                for i, page in enumerate(document.pages_content)
            ]

            return res

        except Exception:
            raise

    def cast_to_langchain(self):
        """Casts a DocumentChunk class object into a langchain.Document object."""
        document = langchain_core.documents.Document(
            page_content=self.text_content,
            metadata={"id": self.id, "context": self.context_description},
        )

        return document


###########################################################
# RAG Classes
###########################################################
class RAG(ABC):
    """Abstract class that represents a RAG pipeline."""

    name: str

    @abstractmethod
    def create_index():
        raise NotImplementedError

    @abstractmethod
    def create_index_from_filename(self, filename: str):
        """Create the index from the filename."""
        raise NotImplementedError

    @abstractmethod
    def create_index_from_directory(self, directory_name: str):
        """Create the index from the directory_name."""
        raise NotImplementedError

    @abstractmethod
    def create_index_from_dataset(self, dataset_name: str):
        """Create the index from a dataset by name."""
        raise NotImplementedError

    @abstractmethod
    def retrieve(self, question: RagQuestion) -> RagAnswer:
        """Retrieve the answer to the question and returns a RagAnswer."""
        raise NotImplementedError

    @abstractmethod
    def retrieve_dataset(self, dataset: RagDataset) -> RagDatasetAnswers:
        """Responds to every question in the dataset."""
        raise NotImplementedError

    def run_multiple_datasets(
        self, dataset_names: list[str], save_results: bool = True
    ) -> "RagDatasetResults":
        """Run RAG evaluation on multiple datasets and optionally save results. This method can be shared across all RAG implementations.

        Args:
            dataset_names: List of dataset names to evaluate
            save_results: Whether to save results to files

        Returns:
            RagDatasetResults: Combined results from all datasets

        """
        from datetime import datetime

        from src.datasets.datasets import load_dataset

        all_results = {}

        for dataset_name in dataset_names:
            try:
                # Load dataset
                dataset = load_dataset(dataset_name)
                if not dataset:
                    continue

                # Create index from dataset documents (if not already created)
                self.create_index_from_dataset(dataset_name)

                # Run evaluation
                dataset_answers = self.retrieve_dataset(dataset)  # type: ignore #TODO why do we have 2 classes with the same name?

                # Save individual dataset results if requested
                if save_results:
                    # TODO: Implement dataset answers saving
                    pass

                all_results[dataset_name] = dataset_answers

            except Exception:
                continue

        # Create combined results
        combined_results = RagDatasetResults(
            rag_name=self.name,
            version=getattr(self, "version", "1.0.0"),
            creation_date=datetime.now().isoformat(),
            last_update=datetime.now().isoformat(),
            datasets=all_results,
        )

        # Save combined results if requested
        if save_results and all_results:
            # TODO: Implement combined results saving
            pass

        return combined_results


# ###########################################################
# # Azure LLM
# ###########################################################
# class AzureMistralConfig(BaseModel):
#     """
#     Configuration for a Mistral model on Azure.
#     """

#     api_key: str
#     endpoint: str = "https://mistral-medium-2505-jozlq.eastus2.models.ai.azure.com/v1/chat/completions"
#     temperature: float = 0.3
#     max_tokens: int = 8192
#     top_p: float = 0.95
#     model: str | None = None
#     max_retries: int = 5
#     retry_delay: float = 2.0

#     model_config = {"arbitrary_types_allowed": True}

#     def __init__(self, **data):
#         super().__init__(**data)
#         self._rate_limiter: Optional[RateLimiter] = None

#     @property
#     def rate_limiter(self) -> Optional[RateLimiter]:
#         return self._rate_limiter

#     @rate_limiter.setter
#     def rate_limiter(self, value: Optional[RateLimiter]):
#         self._rate_limiter = value

#     def call_mistral_api(self, sys_msg: str, user_msg: str) -> dict | None:
#         """
#         Responds to the query user_msg by the prompt sys_msg with rate limiting and retries.
#         """
#         # Initialize rate limiter if not set (default: 1 call per second)
#         if self.rate_limiter is None:
#             self.rate_limiter = RateLimiter(max_calls_per_second=1.0)

#         messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

#         payload = {
#             "messages": messages,
#             "temperature": self.temperature,
#             "max_tokens": self.max_tokens,
#             "top_p": self.top_p,
#         }

#         if self.model:
#             payload["model"] = self.model

#         headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

#         for attempt in range(self.max_retries + 1):
#             try:
#                 # Wait for rate limiter before making the call
#                 self.rate_limiter.wait_if_needed()

#                 resp = requests.post(self.endpoint, headers=headers, data=json.dumps(payload), timeout=100)
#                 resp.raise_for_status()
#                 data = resp.json()

#                 content = data["choices"][0]["message"]["content"]
#                 content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)
#                 try:
#                     response = json.loads(content)
#                 except json.JSONDecodeError:
#                     response = ast.literal_eval(content)

#                 return response

#             except requests.exceptions.HTTPError as e:
#                 if e.response.status_code == 429 and attempt < self.max_retries:
#                     time.sleep(self.retry_delay)
#                     # Increase delay for exponential backoff
#                     self.retry_delay *= 2
#                     continue
#                 else:
#                     if attempt == self.max_retries:
#                         return None
#                     time.sleep(self.retry_delay)
#                     continue
#             except Exception as e:
#                 if attempt == self.max_retries:
#                     return None
#                 time.sleep(self.retry_delay)
#                 continue

#         return None
