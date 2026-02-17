from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass
class Scores:
    """Scores for retrieval metrics."""

    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    ndcg: float | None = None
    mrr: float | None = None
    map: float | None = None
    hit_rate: float | None = None
    r_precision: float | None = None


class ValidationScores(BaseModel):
    """Scores from 1 to 10 given to a generated question to assess its quality.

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
    reviewed_by_human: (
        bool  # should be true if created by humans, and false otherwise unless humans verified every question
    )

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
