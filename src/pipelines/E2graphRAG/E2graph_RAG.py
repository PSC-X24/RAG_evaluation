from __future__ import annotations

from typing import TYPE_CHECKING

from src.architecture.RAG import RAG
from src.extensions.Propositions import PropositionExtractor
from src.pipelines.baselineChunker import BaselineChunker
from src.pipelines.E2graphRAG.E2graph_IndexerRetriever import E2GraphIndexerRetriever
from src.pipelines.mistralInference import MistralInference

if TYPE_CHECKING:
    from src.extensions.ReferenceResolver import ReferenceResolver


class E2GraphRAG(RAG):
    """E2graph RAG implementation.

    Proposition-based indexing (small-to-big) is handled entirely inside
    ``E2GraphIndexerRetriever``.  Pass a ``PropositionExtractor`` instance to
    activate it; ``index()`` and ``retrieve()`` on the indexer handle the rest
    automatically -- no overrides needed in the RAG layer.

    Args:
        summary_tree_clustering_strategy: Clustering strategy forwarded to the indexer.
        proposition_extractor: Optional PropositionExtractor. Forwarded to the indexer.
        reference_resolver: Optional ReferenceResolver for resolving pronouns in documents before chunking.
    """

    def __init__(
        self,
        cache_folder_name: str,
        summary_tree_clustering_strategy: str = "document",
        use_hyde_dense: bool = False,
        retrieval_start: str = "local",
        use_bm25_support_path_retrieval: bool = True,
        use_reworked_occurrence_scoring: bool = False,
        proposition_extractor: PropositionExtractor | None = None,
        reference_resolver: ReferenceResolver | None = None,
    ) -> None:
        chunker = BaselineChunker()
        indexer = E2GraphIndexerRetriever(
            cache_folder_name=cache_folder_name,
            summary_tree_clustering_strategy=summary_tree_clustering_strategy,
            use_hyde_dense=use_hyde_dense,
            retrieval_start=retrieval_start,
            use_bm25_support_path_retrieval=use_bm25_support_path_retrieval,
            use_reworked_occurrence_scoring=use_reworked_occurrence_scoring,
            proposition_extractor=proposition_extractor,
        )
        inference = MistralInference()
        super().__init__(chunker, indexer, inference, reference_resolver=reference_resolver)
