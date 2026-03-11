from __future__ import annotations

from src.architecture.RAG import RAG
from src.pipelines.baselineChunker import BaselineChunker
from src.pipelines.E2graphRAG.E2graph_IndexerRetriever import E2GraphIndexerRetriever
from src.pipelines.mistralInference import MistralInference

try:
    from src.extensions.Propositions import PropositionExtractor
except ImportError:
    PropositionExtractor = None  # type: ignore[assignment,misc]


class E2GraphRAG(RAG):
    """E2graph RAG implementation.

    Proposition-based indexing (small-to-big) is handled entirely inside
    ``E2GraphIndexerRetriever``.  Pass a ``PropositionExtractor`` instance to
    activate it; ``index()`` and ``retrieve()`` on the indexer handle the rest
    automatically -- no overrides needed in the RAG layer.

    Args:
        summary_tree_clustering_strategy: Clustering strategy forwarded to the indexer.
        proposition_extractor: Optional PropositionExtractor. Forwarded to the indexer.
    """

    def __init__(
        self,
        summary_tree_clustering_strategy: str = "document",
        proposition_extractor: "PropositionExtractor | None" = None,
    ) -> None:
        chunker = BaselineChunker()
        indexer = E2GraphIndexerRetriever(
            summary_tree_clustering_strategy=summary_tree_clustering_strategy,
            proposition_extractor=proposition_extractor,
        )
        inference = MistralInference()
        super().__init__(chunker, indexer, inference)
