"""Retrieval area barrel: BM25 and metadata-filtering helpers.

For explicit paths use ``src.components.retrieval.bm25.*`` or ``metadata_filtering``."""

from .bm25 import QueryProcessor, score_bm25
from .metadata_filtering import (
    DocumentFilter,
    FeatureExtractor,
    features_map_to_dataframe,
)

__all__ = [
    "DocumentFilter",
    "FeatureExtractor",
    "QueryProcessor",
    "features_map_to_dataframe",
    "score_bm25",
]
