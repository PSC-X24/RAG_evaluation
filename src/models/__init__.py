"""Module to setup the different models that are present in classes.py."""

from .dataset import (
    RagDataset,
    RagDatasetAnswer,
    RagDatasetAnswers,
    RagDatasetQuestion,
    RagDatasetResults,
)
from .document import (
    Chunk,
    ChunkedDocument,
    ImageChunk,
    SourceDocument,
    TableChunk,
    TextChunk,
)
from .question_answer import RagAnswer, RagQuestion
from .scores import Scores, ValidationScores

__all__ = [
    RagDataset,
    RagDatasetQuestion,
    RagDatasetAnswer,
    RagDatasetAnswers,
    RagDatasetResults,
    Scores,
    ValidationScores,
    RagAnswer,
    RagQuestion,
    SourceDocument,
    ChunkedDocument,
    Chunk,
    TextChunk,
    ImageChunk,
    TableChunk,
]
