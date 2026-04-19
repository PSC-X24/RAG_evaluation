from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

from pydantic import BaseModel, model_validator

from .question_answer import RagAnswer, RagQuestion
from .scores import Scores, ValidationScores

logger = logging.getLogger(__name__)


class RagDatasetQuestion(RagQuestion):
    """A single question from a dataset."""

    member_of_dataset: str  # which dataset this questions is from
    id: str  # unique id given to the question
    context: str  # context that was used to generate the question
    question: str  # question generated from context
    answer: str  # expected answer to the question based on the context
    relevant_chunks: list[str]  # list of the relevant chunks expected to be retrieved for that question.
    validation_scores: ValidationScores

    def to_json(self) -> dict[str, object]:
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
    def from_json(cls, data: dict[str, Any]) -> RagDatasetQuestion:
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
    relevant_chunks: list[str] = []  # expected relevant chunks for this question (from dataset)
    retrieved_chunks_content: list[str] = []  # actual content text of retrieved chunks for LLM evaluation

    @model_validator(mode="after")
    def _validate_alignment(self) -> RagDatasetAnswer:
        """Validate 1:1 alignment between retrieved_chunks and retrieved_chunks_content.
        
        This ensures that when both fields are populated, they have the same length.
        This is critical for LLM-as-Judge evaluation which relies on chunk content.
        
        - If both fields are populated and have different lengths, raise an error.
        - If retrieved_chunks_content is empty and retrieved_chunks has data, raise an error
          (LLM-as-Judge cannot evaluate without chunk content).
        - If both are empty, pass validation silently (allowed for stub evaluation).
        """
        num_chunks = len(self.retrieved_chunks)
        num_content = len(self.retrieved_chunks_content)
        
        # Case 1: Both populated - must be 1:1 aligned
        if num_chunks > 0 and num_content > 0 and num_chunks != num_content:
            raise ValueError(
                f"Alignment mismatch: retrieved_chunks ({num_chunks}) != "
                f"retrieved_chunks_content ({num_content}). "
                f"Question ID: {self.question_id}"
            )
        
        # Case 2: Only chunks populated - ERROR (data loss)
        if num_chunks > 0 and num_content == 0:
            raise ValueError(
                f"Question {self.question_id}: retrieved_chunks_content is empty but "
                f"retrieved_chunks has {num_chunks} items. LLM-as-Judge evaluation requires "
                f"chunk content. Ensure retrieved_chunks_content is populated alongside retrieved_chunks."
            )
        
        return self

    def to_json(self) -> dict[str, object]:
        """Convert to JSON-serializable dictionary."""
        return {
            "member_of_dataset": self.member_of_dataset,
            "question_id": self.question_id,
            "answer": self.answer,
            "retrieved_chunks": self.retrieved_chunks,
            "retrieved_chunks_content": self.retrieved_chunks_content,
            "relevant_chunks": self.relevant_chunks,
            "k": self.k,
            "scores": asdict(self.scores) if self.scores else None,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RagDatasetAnswer:
        """Create from JSON-serializable dictionary."""
        scores_data = data.get("scores")
        scores = Scores(**scores_data) if scores_data else None

        return cls(
            member_of_dataset=data["member_of_dataset"],
            question_id=data["question_id"],
            answer=data["answer"],
            retrieved_chunks=data["retrieved_chunks"],
            retrieved_chunks_content=data.get("retrieved_chunks_content", []),  # Handle old format (backward compatible)
            relevant_chunks=data.get("relevant_chunks", []),
            k=data.get("k", None),  # Default to None if k not present
            scores=scores,
        )


class RagDatasetAnswers(BaseModel):
    """RAG pipeline answers to the questions of a given dataset."""

    dataset_name: str  # Name of the dataset the answers are from
    timestamp: str  # When was the answer created
    answers: dict[str, RagDatasetAnswer]  # Mapping from question id to the answer

    def to_json(self) -> dict[str, object]:
        """Convert to JSON-serializable dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "timestamp": self.timestamp,
            "answers": {qid: answer.to_json() for qid, answer in self.answers.items()},
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RagDatasetAnswers:
        """Create from JSON-serializable dictionary."""
        return cls(
            dataset_name=data["dataset_name"],
            timestamp=data["timestamp"],
            answers={qid: RagDatasetAnswer.from_json(answer_data) for qid, answer_data in data["answers"].items()},
        )


class RagDatasetResults(BaseModel):
    """Results of a RAG pipeline on multiple datasets."""

    rag_name: str  # name of the rag system
    version: str  # version of the rag system
    creation_date: str  # when were the results first created
    last_update: str  # when were the results last updated
    datasets: dict[str, RagDatasetAnswers]  # the datasets the rag was evaluated on

    def to_json(self) -> dict[str, object]:
        """Convert to JSON-serializable dictionary."""
        return {
            "rag_name": self.rag_name,
            "version": self.version,
            "creation_date": self.creation_date,
            "last_update": self.last_update,
            "datasets": {
                dataset_name: dataset_answers.to_json() for dataset_name, dataset_answers in self.datasets.items()
            },
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RagDatasetResults:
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
    reviewed_by_human: (
        bool  # should be true if created by humans, and false otherwise unless humans verified every question
    )
    total_questions: int  # number of questions present in the dataset
    questions: dict[str, RagDatasetQuestion]  # the questions in the dataset
    lang: str = "en"  # language of the dataset

    def sample_question(self, m: int = 1) -> list[RagDatasetQuestion]:
        """Return a random sample of m different questions.

        If ``m`` exceeds the number of questions in the dataset, all questions are
        returned in random order (same as ``k=min(m, n)`` for ``random.sample``).

        Args:
            m (int): Number of questions to sample. Must be non-negative.

        Returns:
            List[RagDatasetQuestion]: List of randomly sampled questions (length
            ``min(m, n)`` where ``n`` is the dataset size). Empty if the dataset
            has no questions or ``m == 0``.

        """
        import random

        if m < 0:
            raise ValueError("m must be non-negative")
        keys = list(self.questions.keys())
        if not keys or m == 0:
            return []
        k = min(m, len(keys))
        idx = random.sample(keys, k=k)
        return [self.questions[qid] for qid in idx]

    def get_question(self, question_id: str, default: RagDatasetQuestion | None = None) -> RagDatasetQuestion | None:
        """Retrieve a question by its ID using the .get() method.

        Args:
            question_id (str): The ID of the question to retrieve.
            default (RagDatasetQuestion | None): The default value to return if question not found.

        Returns:
            RagDatasetQuestion | None: The question object if found, else default.

        """
        return self.questions.get(question_id, default)

    def load_documents(
        self,
        *,
        refresh_cache: bool = False,
        reference_resolver=None,
        proposition_extractor=None,
        use_legacy_pdf_parser: bool = False,
        verbose: bool = True,
    ) -> list:
        """Load source documents for this dataset.

        This is a convenience wrapper around ``load_documents_from_dataset`` that
        binds the current ``dataset_name`` from the dataset instance.
        """
        from src.datasets.datasets_loader import load_documents_from_dataset

        return load_documents_from_dataset(
            dataset_name=self.dataset_name,
            refresh_cache=refresh_cache,
            reference_resolver=reference_resolver,
            proposition_extractor=proposition_extractor,
            use_legacy_pdf_parser=use_legacy_pdf_parser,
            verbose=verbose,
        )

    def to_json(self) -> dict[str, object]:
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
            "questions": {qid: question.to_json() for qid, question in self.questions.items()},
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RagDataset:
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
                qid: RagDatasetQuestion.from_json(question_data) for qid, question_data in data["questions"].items()
            },
        )
