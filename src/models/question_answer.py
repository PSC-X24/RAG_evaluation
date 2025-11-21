from typing import Optional, List, Dict, Any
from dataclasses import asdict
from pydantic import BaseModel

from .scores import Scores


class RagAnswer(BaseModel):
    """Elementary RAG answer to a question"""

    answer: str  # raw answer
    retrieved_chunks: List[
        str
    ]  # chunks retrieved by a RAG pipeline for a given question
    k: Optional[int] = (
        None  # number of chunks that were supposed to be retrieved (top_k parameter)
    )
    scores: Optional[Scores] = None  # retrieval metrics scores

    def __str__(self) -> str:
        out = f"Answer: {self.answer}\n"
        out += f"Retrieved Chunks: {' '.join(self.retrieved_chunks)}"
        return out

    def __repr__(self) -> str:
        return (
            f"RagAnswer(answer={self.answer}, retrieved_chunks={self.retrieved_chunks})"
        )

    def to_json(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "answer": self.answer,
            "retrieved_chunks": self.retrieved_chunks,
            "k": self.k,
            "scores": asdict(self.scores) if self.scores else None,
        }

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "RagAnswer":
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
    """Elementary RAG question"""

    question: str

    def __str__(self) -> str:
        out = f"Question: {self.question}"
        return out

    def __repr__(self) -> str:
        return f"RagQuestion(question={self.question})"

    def to_json(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {"question": self.question}

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "RagQuestion":
        """Create from JSON-serializable dictionary."""
        return cls(question=data["question"])
