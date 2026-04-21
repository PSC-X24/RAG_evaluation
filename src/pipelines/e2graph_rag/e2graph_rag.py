from __future__ import annotations

from collections.abc import Iterator

from src.components.chunking import BaselineChunker
from src.components.inference.mistral_inference import LocalLLMInference
from src.core.architecture.rag import RAG

from .e2graph_indexer_retriever import E2GraphIndexerRetriever


class E2GraphRAG(RAG):
    """Embedding-less E2graph RAG implementation.

    Builds a co-occurrence entity graph over the input chunks and retrieves
    by walking the graph (path / local / occurrence). No summary tree, no
    dense index, no HyDE, no proposition-based indexing.

    Args:
        cache_folder_name: Folder under the repo root used to cache the graph.
        retrieval_start: ``"path"``, ``"local"`` or ``"occurrence"``.
        use_bm25_support_path_retrieval: Whether to use BM25 scoring in path retrieval.
        use_reworked_occurrence_scoring: Whether to normalize occurrence counts.
    """

    def __init__(
        self,
        cache_folder_name: str,
        retrieval_start: str = "local",
        use_bm25_support_path_retrieval: bool = False,
        use_reworked_occurrence_scoring: bool = False,
    ) -> None:
        chunker = BaselineChunker()
        indexer = E2GraphIndexerRetriever(
            cache_folder_name=cache_folder_name,
            retrieval_start=retrieval_start,
            use_bm25_support_path_retrieval=use_bm25_support_path_retrieval,
            use_reworked_occurrence_scoring=use_reworked_occurrence_scoring,
        )
        inference = LocalLLMInference()
        super().__init__(chunker, indexer, inference)


class E2GraphRAGConfig:
    """Configuration class.

    ``None`` means "iterate every value for this dimension"; setting a value
    pins it to that specific choice.
    """

    def __init__(
        self,
        retrieval_start: str | None = None,
        use_bm25_support_path_retrieval: bool | None = None,
        use_reworked_occurrence_scoring: bool | None = None,
    ) -> None:
        self.retrieval_start = retrieval_start
        self.use_bm25_support_path_retrieval = use_bm25_support_path_retrieval
        self.use_reworked_occurrence_scoring = use_reworked_occurrence_scoring
        self.is_fully_defined = all(
            field is not None
            for field in [
                retrieval_start,
                use_bm25_support_path_retrieval,
                use_reworked_occurrence_scoring,
            ]
        )

    def __str__(self) -> str:
        return (
            f"E2GraphRAGConfig(retrieval_start={self.retrieval_start}, "
            f"bm25_path_retrieval={self.use_bm25_support_path_retrieval}, "
            f"rework_occurrence_score={self.use_reworked_occurrence_scoring})"
        )

    def cache_compatible_with(self, other: E2GraphRAGConfig) -> bool:
        """All retrieval-only knobs share the same cached graph."""
        if not self.is_fully_defined or not other.is_fully_defined:
            raise ValueError("Both configs must be fully defined to check cache compatibility.")
        return True

    def sort_key(self) -> tuple:
        """Return a stable ordering key for retrieval-only settings."""
        return (
            self.retrieval_start,
            self.use_bm25_support_path_retrieval,
            self.use_reworked_occurrence_scoring,
        )

    def resolve_config(self) -> list[E2GraphRAGConfig]:
        """Resolve all ``None`` parameters to a list of fully-defined configs."""

        def _expand(value, options):
            return options if value is None else [value]

        options = {
            "retrieval_start": _expand(self.retrieval_start, ["path", "local", "occurrence"]),
            "use_bm25_support_path_retrieval": _expand(self.use_bm25_support_path_retrieval, [False, True]),
            "use_reworked_occurrence_scoring": _expand(self.use_reworked_occurrence_scoring, [False, True]),
        }

        resolved: list[E2GraphRAGConfig] = []
        for rs in options["retrieval_start"]:
            for bm25 in options["use_bm25_support_path_retrieval"]:
                for rework in options["use_reworked_occurrence_scoring"]:
                    if bm25 and rs != "path":
                        continue
                    resolved.append(
                        E2GraphRAGConfig(
                            retrieval_start=rs,
                            use_bm25_support_path_retrieval=bm25,
                            use_reworked_occurrence_scoring=rework,
                        )
                    )
        return resolved

    def generate_rags(self, more_configs: list[E2GraphRAGConfig]) -> Iterator[tuple[E2GraphRAG, bool]]:
        """Yield ``(rag, can_recycle_cache)`` pairs for each resolved config."""
        resolved_configs = self.resolve_config()
        for conf in more_configs:
            resolved_configs += conf.resolve_config()

        ordered_configs = sorted(resolved_configs, key=lambda c: c.sort_key())

        previous_config: E2GraphRAGConfig | None = None
        cache_folder_name = ".cache/cache_E2graphRAG_config"

        for config in ordered_configs:
            can_recycle_cache = previous_config is not None
            rag = E2GraphRAG(
                cache_folder_name=cache_folder_name,
                retrieval_start=config.retrieval_start or "local",
                use_bm25_support_path_retrieval=bool(config.use_bm25_support_path_retrieval),
                use_reworked_occurrence_scoring=bool(config.use_reworked_occurrence_scoring),
            )
            rag.config = config  # attach config for reporting
            yield rag, can_recycle_cache
            previous_config = config

    def to_json(self) -> dict:
        return {
            "retrieval_start": self.retrieval_start,
            "use_bm25_support_path_retrieval": self.use_bm25_support_path_retrieval,
            "use_reworked_occurrence_scoring": self.use_reworked_occurrence_scoring,
        }
