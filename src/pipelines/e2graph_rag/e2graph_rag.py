from __future__ import annotations

from collections.abc import Iterator

from src.components.chunking import BaselineChunker, PropositionChunker
from src.components.inference.mistral_inference import MistralInference
from src.core.architecture.rag import RAG

from .e2graph_indexer_retriever import E2GraphIndexerRetriever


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
        cache_folder_name: str,
        summary_tree_clustering_strategy: str = "document",
        use_hyde_dense: bool = False,
        retrieval_start: str = "local",
        use_legacy_query: bool = False,
        use_bm25_support_path_retrieval: bool = True,
        use_reworked_occurrence_scoring: bool = False,
        chunk_as_propositions_list: bool = False,
        use_page_breaks: bool = True,
    ) -> None:
        proposition_extractor = None  # Outdated usage, handled inside documents loading / chunking now.
        chunker = (
            BaselineChunker(use_page_breaks=use_page_breaks) if not chunk_as_propositions_list else PropositionChunker()
        )
        indexer = E2GraphIndexerRetriever(
            cache_folder_name=cache_folder_name,
            summary_tree_clustering_strategy=summary_tree_clustering_strategy,
            use_hyde_dense=use_hyde_dense,
            retrieval_start=retrieval_start,
            use_legacy_query=use_legacy_query,
            use_bm25_support_path_retrieval=use_bm25_support_path_retrieval,
            use_reworked_occurrence_scoring=use_reworked_occurrence_scoring,
            proposition_extractor=proposition_extractor,
        )
        inference = MistralInference()
        super().__init__(chunker, indexer, inference)


class E2GraphRAGConfig:
    """Configuration class.
    None -> iterate all options, set -> specific option to use.
    """

    def __init__(
        self,
        summary_tree_clustering_strategy: str | None = None,
        use_hyde_dense: bool | None = None,
        retrieval_start: str | None = None,
        use_legacy_query: bool | None = None,
        use_bm25_support_path_retrieval: bool | None = None,
        use_reworked_occurrence_scoring: bool | None = None,
        chunk_as_propositions_list: bool | None = None,
    ) -> None:
        self.summary_tree_clustering_strategy = summary_tree_clustering_strategy
        self.use_hyde_dense = use_hyde_dense
        self.retrieval_start = retrieval_start
        self.use_legacy_query = use_legacy_query
        self.use_bm25_support_path_retrieval = use_bm25_support_path_retrieval
        self.use_reworked_occurrence_scoring = use_reworked_occurrence_scoring
        self.chunk_as_propositions_list = chunk_as_propositions_list
        self.is_fully_defined = all(
            field is not None
            for field in [
                summary_tree_clustering_strategy,
                use_hyde_dense,
                retrieval_start,
                use_legacy_query,
                use_bm25_support_path_retrieval,
                use_reworked_occurrence_scoring,
                chunk_as_propositions_list,
            ]
        )

    def __str__(self) -> str:
        return (
            f"E2GraphRAGConfig(tree_clustering={self.summary_tree_clustering_strategy}, "
            f"hyde={self.use_hyde_dense}, retrieval_start={self.retrieval_start}, "
            f"legacy_query={self.use_legacy_query}, bm25_path_retrieval={self.use_bm25_support_path_retrieval}, "
            f"rework_occurrence_score={self.use_reworked_occurrence_scoring}, "
            f"proposition_list={self.chunk_as_propositions_list})"
        )

    def cache_compatible_with(self, other: E2GraphRAGConfig) -> bool:
        """Check if this config is cache-compatible with another config.

        Cache compatibility only depends on settings that change the indexed
        artifacts on disk (summary tree, entity graph, leaf ordering), not on
        retrieval-time knobs. Two configs are compatible when they produce the
        same chunk stream and the same summary-tree clustering.

        Compatible (retrieval-only) differences:
        - ``use_hyde_dense``
        - ``retrieval_start``
        - ``use_legacy_query``
        - ``use_bm25_support_path_retrieval``
        - ``use_reworked_occurrence_scoring``

        Incompatible (indexing-affecting) differences:
        - ``summary_tree_clustering_strategy``: changes how the summary tree is
          built, thus the FAISS index and node hierarchy.
        - ``chunk_as_propositions_list``: changes the chunker, which changes the
          leaf chunks and the downstream entity graph.

        Both configs must be fully defined to compare compatibility; otherwise
        raise a ValueError.
        """
        if not self.is_fully_defined or not other.is_fully_defined:
            raise ValueError("Both configs must be fully defined to check cache compatibility.")

        return (
            self.summary_tree_clustering_strategy == other.summary_tree_clustering_strategy
            and self.chunk_as_propositions_list == other.chunk_as_propositions_list
        )

    def sort_key(self) -> tuple:
        """Return a stable ordering key for retrieval-only settings.

        The ordering is chosen to minimize disruptive changes between neighbors
        when iterating within a cache-compatible class.
        """
        return (
            self.use_legacy_query,
            self.retrieval_start,
            self.use_hyde_dense,
            self.use_bm25_support_path_retrieval,
            self.use_reworked_occurrence_scoring,
        )

    def resolve_config(self) -> list[E2GraphRAGConfig]:
        """Resolve all None parameter to a list of fully defined configs."""

        def _expand(value, options):
            return options if value is None else [value]

        def _iter_option_grid(option_lists: list[list]):
            """Yield value tuples for the cartesian product."""
            if not option_lists:
                yield tuple()
                return

            indices = [0] * len(option_lists)

            def _walk(dim: int):
                if dim == len(option_lists):
                    yield tuple(values)
                    return
                for i, val in enumerate(option_lists[dim]):
                    indices[dim] = i
                    values[dim] = val
                    yield from _walk(dim + 1)

            values: list = [None] * len(option_lists)
            yield from _walk(0)

        options = {
            "summary_tree_clustering_strategy": _expand(
                self.summary_tree_clustering_strategy,
                ["document", "k-means", "k-clusters", "entity", "entity-normalized"],
            ),
            "chunk_as_propositions_list": _expand(self.chunk_as_propositions_list, [False, True]),
            "use_hyde_dense": _expand(self.use_hyde_dense, [False, True]),
            "retrieval_start": _expand(self.retrieval_start, ["path", "local", "occurrence", "dense"]),
            "use_legacy_query": _expand(self.use_legacy_query, [False, True]),
            "use_bm25_support_path_retrieval": _expand(
                self.use_bm25_support_path_retrieval,
                [False, True],
            ),
            "use_reworked_occurrence_scoring": _expand(
                self.use_reworked_occurrence_scoring,
                [False, True],
            ),
        }

        option_keys = list(options.keys())
        option_lists = [options[key] for key in option_keys]

        resolved_configs: list[E2GraphRAGConfig] = []

        for values in _iter_option_grid(option_lists):
            settings = dict(zip(option_keys, values))

            if settings["use_legacy_query"]:
                # Legacy query is only compatible with the original retrieval setup (hyde_dense off, local retrieval, BM25 support path retrieval on, original occurrence scoring), so skip incompatible combinations to save time.
                if (
                    settings["use_hyde_dense"]
                    or settings["retrieval_start"] != "local"
                    or settings["use_bm25_support_path_retrieval"]
                    or settings["use_reworked_occurrence_scoring"]
                ):
                    print(f"Skipping incompatible config with legacy query: {settings}")
                    continue

            if settings["use_reworked_occurrence_scoring"] and settings["retrieval_start"] == "dense":
                print("Skipped a config with strategy=='dense' and use_reworked_occurrence_scoring==True.")
                continue

            if settings["use_bm25_support_path_retrieval"] and settings["retrieval_start"] != "path":
                print("Skipped a config with use_bm25_support_path_retrieval==True and retrieval_start!='path'.")
                continue

            resolved_configs.append(
                E2GraphRAGConfig(
                    summary_tree_clustering_strategy=settings["summary_tree_clustering_strategy"],
                    use_hyde_dense=settings["use_hyde_dense"],
                    retrieval_start=settings["retrieval_start"],
                    use_legacy_query=settings["use_legacy_query"],
                    use_bm25_support_path_retrieval=settings["use_bm25_support_path_retrieval"],
                    use_reworked_occurrence_scoring=settings["use_reworked_occurrence_scoring"],
                    chunk_as_propositions_list=settings["chunk_as_propositions_list"],
                )
            )

        return resolved_configs

    def generate_rags(self, more_configs: list[E2GraphRAGConfig]) -> Iterator[tuple[E2GraphRAG, bool]]:
        """
        Generate E2GraphRAG instances from this config, iterating over None values.

        Each pair in the returned list is (E2GraphRAG instance, is_cache_compatible_with_previous_instance).
        The bool corresponds to "can_recycle_cache" in initialize_from_documents."""

        resolved_configs = self.resolve_config()
        for conf in more_configs:
            resolved_configs += conf.resolve_config()

        cache_classes: list[list[E2GraphRAGConfig]] = []
        for config in resolved_configs:
            placed = False
            for group in cache_classes:
                if config.cache_compatible_with(group[0]):
                    group.append(config)
                    placed = True
                    break
            if not placed:
                cache_classes.append([config])

        ordered_configs: list[E2GraphRAGConfig] = []
        for group in cache_classes:
            ordered_configs.extend(sorted(group, key=lambda cfg: cfg.sort_key()))

        previous_config: E2GraphRAGConfig | None = None
        cache_folder_name = ".cache/cache_E2graphRAG_config"
        n_recycle_needed = 0

        for config in ordered_configs:
            can_recycle_cache = previous_config is not None and config.cache_compatible_with(previous_config)
            if not can_recycle_cache:
                n_recycle_needed += 1

            rag = E2GraphRAG(
                cache_folder_name=cache_folder_name,
                summary_tree_clustering_strategy=config.summary_tree_clustering_strategy or "document",
                use_hyde_dense=bool(config.use_hyde_dense),
                retrieval_start=config.retrieval_start or "local",
                use_legacy_query=bool(config.use_legacy_query),
                use_bm25_support_path_retrieval=bool(config.use_bm25_support_path_retrieval),
                use_reworked_occurrence_scoring=bool(config.use_reworked_occurrence_scoring),
                chunk_as_propositions_list=bool(config.chunk_as_propositions_list),
            )

            rag.config = config  # Attach config to the RAG instance for reference.

            yield rag, can_recycle_cache
            previous_config = config

        assert n_recycle_needed == len(cache_classes), "Logic error in cache compatibility grouping."

    def to_json(self) -> dict:
        """Serialize the config to a JSON-compatible dictionary."""
        return {
            "summary_tree_clustering_strategy": self.summary_tree_clustering_strategy,
            "use_hyde_dense": self.use_hyde_dense,
            "retrieval_start": self.retrieval_start,
            "use_legacy_query": self.use_legacy_query,
            "use_bm25_support_path_retrieval": self.use_bm25_support_path_retrieval,
            "use_reworked_occurrence_scoring": self.use_reworked_occurrence_scoring,
            "chunk_as_propositions_list": self.chunk_as_propositions_list,
        }
