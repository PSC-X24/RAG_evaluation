from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
from tqdm import tqdm
from transformers import AutoTokenizer, Pipeline

from src.components.augmentation.propositions import PropositionExtractor
from src.components.chunking import BaselineChunker, tokenizer_mistral_7b
from src.components.inference.llm_client import get_default_llm
from src.core.architecture.chunking import Chunk
from src.core.architecture.index_retrieve import Database, IndexerRetriever
from src.pipelines.e2graph_rag.build_summary_tree import build_tree, visualize_summary_tree
from src.pipelines.e2graph_rag.extract_graph import SpacyExtractor, extract_graph
from src.pipelines.e2graph_rag.legacy_query import Retriever as LegacyRetriever
from src.pipelines.e2graph_rag.query import Retriever


class SummaryTree(Database):
    """A summary tree database structure for storing and retrieving chunks."""

    tree: dict[str, dict] | None = None  # The summary tree structure, with
    # leaf key in the format of "leaf_{i}"
    # key format for summaries: summary_{level}_{i}

    def build_summary_tree(
        self,
        text_chunks: list[str],
        llm: Pipeline,
        tokenizer: AutoTokenizer,
        overlap: int,
        merge_num: int,
        strategy: str,
        cache_folder: str,
        recycle_cache=False,
        *,
        show_pbar: bool = True,
    ):
        """Build the summary tree from the text chunks."""
        print("Building summary tree...")
        result, execution_time = build_tree(
            text_chunks,
            llm,
            tokenizer,
            overlap,
            merge_num,
            strategy=strategy,
            recycle_cache=recycle_cache,
            cache_folder=cache_folder,
            show_pbar=show_pbar,
        )
        self.tree = result  # type: ignore

    def serialize(self) -> bytes:
        """Serialize the database to a savable binary format."""
        raise NotImplementedError("Serialization not implemented for Summary_tree.")

    def deserialize(self, data: bytes):
        """Deserializes the database from a binary format."""
        raise NotImplementedError("Deserialization not implemented for Summary_tree.")


class EntityGraph(Database):
    """Graph with undirected weighted edge between any two entities that co-occur within the same sentence, where the edge weight reflects their sentence-level co-occurrence frequency."""

    graph: nx.Graph | None = None  # The entity graph structure.
    index: dict | None = None  # Mapping from entity to node index in the graph.
    appearance_count: dict | None = (
        None  # Mapping from entity to its appearance count in the text and each leaf to the entities it contains.
    )

    def build_graph(
        self,
        text_chunks: list[str],
        cache_folder: str,
        nlp: SpacyExtractor | None = None,
        use_cache: bool = False,
        *,
        show_pbar: bool = True,
    ):
        if nlp is None:
            nlp = SpacyExtractor()
        (G, index, appearance_count), execution_time = extract_graph(
            text=text_chunks,
            nlp=nlp,
            cache_folder=cache_folder,
            use_cache=use_cache,
            show_pbar=show_pbar,
        )
        self.graph = G
        self.index = index
        self.appearance_count = appearance_count

    def serialize(self) -> bytes:
        """Serialize the database to a savable binary format."""
        raise NotImplementedError("Serialization not implemented for Entity_graph.")

    def deserialize(self, data: bytes):
        """Deserialize the database from a binary format."""
        raise NotImplementedError("Deserialization not implemented for Entity_graph.")


class E2GraphDatabase(Database):
    """Combine all the databases needed for E2graph IndexerRetriever."""

    def __init__(self, cache_folder: str, nlp: SpacyExtractor | None = None):
        self.summary_tree = SummaryTree()
        self.entity_graph = EntityGraph()
        self.entity_to_leaf = {}
        self.leaf_to_entity = {}
        self.nlp = nlp if nlp is not None else SpacyExtractor()
        self.cache_folder = cache_folder

    def build_database(
        self,
        text_chunks: list[str],
        llm: Any,
        tokenizer: AutoTokenizer,
        overlap: int,
        merge_num: int,
        strategy: str,
        use_cache=False,
        *,
        show_pbar: bool = True,
    ):
        with tqdm(
            total=2,
            desc="E2Graph database",
            unit="stage",
            disable=not show_pbar,
        ) as stage_bar:
            self.summary_tree.build_summary_tree(
                text_chunks,
                llm,
                tokenizer,
                overlap,
                merge_num,
                strategy=strategy,
                recycle_cache=use_cache,
                cache_folder=self.cache_folder,
                show_pbar=show_pbar,
            )
            stage_bar.set_postfix_str("summary tree done")
            stage_bar.update(1)
            tqdm.write("Summary tree built. Now building entity graph...")
            self.entity_graph.build_graph(
                text_chunks,
                nlp=self.nlp,
                cache_folder=self.cache_folder,
                use_cache=use_cache,
                show_pbar=show_pbar,
            )
            stage_bar.set_postfix_str("entity graph done")
            stage_bar.update(1)
        tqdm.write("Entity graph built.")
        self.entity_to_leaf = self.entity_graph.appearance_count
        self.leaf_to_entity = self.entity_graph.index

    def serialize(self) -> bytes:
        """Serialize the database to a savable binary format."""
        raise NotImplementedError("Serialization not implemented for E2Graph_database.")

    def deserialize(self, data: bytes):
        """Deserialize the database from a binary format."""
        raise NotImplementedError("Deserialization not implemented for E2Graph_database.")


class E2GraphIndexerRetriever(IndexerRetriever):
    """E2Graph indexer/retriever with optional proposition-based indexing (small-to-big).

    When ``proposition_extractor`` is supplied:
    - ``index()`` decomposes each chunk into atomic propositions before building
      the E2Graph database, and stores a ``leaf_id → parent_text`` mapping.
    - ``retrieve()`` transparently expands retrieved proposition leaves back to
      their full source chunk (deduplicating when several propositions share the
      same parent).

    IMPORTANT: Input chunks to ``index()`` should already have pronouns and implicit
    references resolved. This resolution must be done BEFORE chunking on the full
    document text to maintain proper context.

    Example pipeline:
    ```python
    from src.components.augmentation.reference_resolver import ReferenceResolver
    from src.components.chunking import BaselineChunker

    # 1. Resolve pronouns on full document (with full context)
    resolver = ReferenceResolver()
    resolved_text = resolver.resolve_references(full_document_text)

    # 2. Chunk the resolved text
    chunker = BaselineChunker()
    chunks = chunker._chunk_text(resolved_text, ...)

    # 3. Index the resolved chunks
    e2graph = E2GraphIndexerRetriever(
        cache_folder_name="...",
        summary_tree_clustering_strategy="...",
        use_hyde_dense=False,
        proposition_extractor=PropositionExtractor(),
    )
    e2graph.index(chunks, overlap=chunker.overlap())
    ```
    """

    def __init__(
        self,
        cache_folder_name: str,
        summary_tree_clustering_strategy: str,
        use_hyde_dense: bool,
        retrieval_start: str,
        use_legacy_query: bool = False,
        use_bm25_support_path_retrieval: bool = True,
        use_reworked_occurrence_scoring: bool = False,
        proposition_extractor: PropositionExtractor | None = None,
        show_pbar: bool = True,
    ):
        self.llm = get_default_llm()
        self.tokenizer = tokenizer_mistral_7b()
        if os.path.isabs(cache_folder_name):
            self.cache_folder = cache_folder_name
        else:
            project_root = Path(__file__).resolve().parents[3]
            self.cache_folder = str(project_root / cache_folder_name)
        self.database: E2GraphDatabase = E2GraphDatabase(
            cache_folder=self.cache_folder,
        )
        self.strategy = summary_tree_clustering_strategy
        self.retriever = None  # type: ignore
        self.use_hyde = use_hyde_dense
        self.retrieval_start = retrieval_start
        self.use_legacy_query = use_legacy_query
        self.use_bm25_support_path_retrieval = use_bm25_support_path_retrieval
        self.use_reworked_occurrence_scoring = use_reworked_occurrence_scoring
        self.proposition_extractor = proposition_extractor
        self.show_pbar = show_pbar
        self.use_cache = False  # Becomes true if index called with authorize_cache_recycling=True
        # "leaf_i" → parent chunk text. Built by index(), consumed by retrieve().
        self._leaf_to_parent: dict[str, str] = {}
        # "leaf_i" -> source chunk metadata to preserve labels in retrieval output.
        self._leaf_to_chunk_info: dict[str, dict[str, Any]] = {}

    def print_database(self):
        """Print the database."""
        nx.draw(self.database.entity_graph.graph, with_labels=True)  # type: ignore
        plt.show()

        visualize_summary_tree(
            tree=self.database.summary_tree.tree,  # type: ignore
            show_graph=True,
            max_text_len=120,
        )

        # print(self.database.entity_graph.index)
        # print(self.database.entity_graph.appearance_count)

    def initialize_retriever(self):
        """Initialize the retriever with the current database."""
        retriever_cls = LegacyRetriever if self.use_legacy_query else Retriever
        self.retriever = retriever_cls(
            cache_tree=self.database.summary_tree.tree,  # type: ignore
            G=self.database.entity_graph.graph,  # type: ignore
            index=self.database.entity_graph.index,
            appearance_count=self.database.entity_graph.appearance_count,  # type: ignore
            nlp=self.database.nlp,
            tokenizer=self.tokenizer,
            retrieval_start=self.retrieval_start,
            use_bm25_support_path_retrieval=self.use_bm25_support_path_retrieval,
            use_hyde=self.use_hyde,
            use_reworked_occurrence_scoring=self.use_reworked_occurrence_scoring,
            cache_folder=self.cache_folder,
            use_cache=self.use_cache,
            show_pbar=self.show_pbar,
        )

    def index(self, chunks: list[Chunk], overlap: int, authorize_cache_recycling: bool = False):
        """Add the input chunks into its own database.

        NOTE: Input chunks should already have pronouns and implicit references resolved.
        This should be done on the full document BEFORE chunking using ReferenceResolver.
        See the example in the docstring of E2GraphIndexerRetriever class.

        When a ``proposition_extractor`` is configured, each chunk is decomposed
        into atomic propositions (entity-aware). The propositions are what get indexed
        in E2Graph; ``_leaf_to_parent`` maps each leaf ID back to its original source
        chunk for small-to-big expansion at retrieval time.

        Args:
            chunks: The input chunks to be indexed (should have references already resolved).
            overlap: The number of tokens to overlap between chunks.

        """
        if self.proposition_extractor is not None:
            overlap = 0  # No overlap if propositions
            self._leaf_to_parent.clear()
            self._leaf_to_chunk_info.clear()
            proposition_chunks: list[Chunk] = []
            leaf_index = 0

            # Use the NLP extractor already present in the database to extract
            # entities from each chunk. This gives a richer entity list than extracting
            # from short sentences, and ensures consistency with the E2Graph node vocabulary.
            nlp = self.database.nlp

            for chunk in chunks:
                extracted = nlp.naive_extract_graph(chunk.content)
                entities: list[str] = extracted.get("nouns", [])

                props = self.proposition_extractor.chunk_to_propositions_with_entities(chunk, entities)
                for prop in props:
                    leaf_id = f"leaf_{leaf_index}"
                    self._leaf_to_parent[leaf_id] = chunk.content
                    self._leaf_to_chunk_info[leaf_id] = {
                        "document_id": chunk.document_id,
                        "document_title": chunk.document_title,
                        "page_span": chunk.page_span,
                    }
                    leaf_index += 1
                    proposition_chunks.append(prop)

            chunks_to_index = proposition_chunks
        else:
            chunks_to_index = chunks
            self._leaf_to_parent.clear()
            self._leaf_to_chunk_info = {
                f"leaf_{idx}": {
                    "document_id": chunk.document_id,
                    "document_title": chunk.document_title,
                    "page_span": chunk.page_span,
                }
                for idx, chunk in enumerate(chunks_to_index)
            }

        self.use_cache = authorize_cache_recycling

        text_chunks = [chunk.content for chunk in chunks_to_index]

        self.database.build_database(
            text_chunks,
            llm=self.llm,
            tokenizer=self.tokenizer,
            overlap=overlap,
            merge_num=32,
            use_cache=authorize_cache_recycling,
            strategy=self.strategy,
            show_pbar=self.show_pbar,
        )

        self.initialize_retriever()

    def _apply_small_to_big(self, chunks: list[Chunk]) -> list[Chunk]:
        """Expand retrieved proposition leaves back to their full parent chunk.

        ``format_res`` preserves leaf-node IDs in ``metadata["leaf_ids"]``,
        used here for parent lookup (proposition text is unreliable because
        sequential_merge may stitch adjacent propositions together).

        Rules
        -----
        - ``leaf_ids`` present and a matching key exists in ``_leaf_to_parent``
          → content replaced with parent text.
        - Multiple propositions sharing the same parent → deduplicated to one chunk.
        - ``_leaf_to_parent`` empty (normal mode) → chunks returned unchanged.
        """
        if not self._leaf_to_parent and not self._leaf_to_chunk_info:
            return chunks

        expanded: list[Chunk] = []
        seen: set[str] = set()

        for chunk in chunks:
            leaf_ids: list[str] = chunk.metadata.get("leaf_ids", [])
            parent_text: str | None = None
            merged_page_span: list[int] = []
            document_id: int | None = None
            document_title: str | None = None
            for lid in leaf_ids:
                parent_text = self._leaf_to_parent.get(lid)
                leaf_info = self._leaf_to_chunk_info.get(lid)
                if leaf_info:
                    if document_id is None:
                        document_id = leaf_info.get("document_id")
                    if document_title is None:
                        document_title = leaf_info.get("document_title")
                    page_span = leaf_info.get("page_span") or []
                    merged_page_span.extend(page_span)
                if parent_text is not None and not self._leaf_to_chunk_info:
                    break
            normalized_page_span = sorted(set(merged_page_span)) if merged_page_span else None

            if parent_text is None:
                if chunk.content not in seen:
                    seen.add(chunk.content)
                    expanded.append(
                        Chunk(
                            content=chunk.content,
                            metadata=chunk.metadata,
                            document_id=document_id if document_id is not None else chunk.document_id,
                            document_title=document_title if document_title is not None else chunk.document_title,
                            page_span=normalized_page_span if normalized_page_span is not None else chunk.page_span,
                        )
                    )
            else:
                if parent_text in seen:
                    continue
                seen.add(parent_text)
                expanded.append(
                    Chunk(
                        content=parent_text,
                        metadata={k: v for k, v in chunk.metadata.items() if k not in ("parent_content", "leaf_ids")},
                        document_id=document_id if document_id is not None else chunk.document_id,
                        document_title=document_title if document_title is not None else chunk.document_title,
                        page_span=normalized_page_span if normalized_page_span is not None else chunk.page_span,
                    )
                )

        return expanded

    def load_database(self, data: bytes):
        """Load the database from serialized data.

        Args:
            data: The serialized database data.

        """
        raise NotImplementedError
        # self.database.deserialize(data)

    def retrieve(self, query: str, top_k: int = 25) -> list[Chunk]:
        """Retrieve in its database according to user query.

        Args:
            query: The query to retrieve data.

        """
        if self.retriever is None:
            raise ValueError("Retriever not initialized. index() first.")

        result = self.retriever.query(query, debug=True, shortest_path_k=4, max_chunk_setting=top_k)

        if not isinstance(result, dict):
            raise ValueError("Retriever returned invalid result format.")

        retrieved_chunks = result["chunks"]
        if not retrieved_chunks:
            raise ValueError("No chunks retrieved for the given query.")

        return self._apply_small_to_big(retrieved_chunks)


if __name__ == "__main__":
    nb_of_lines = 20

    with open("tests/fixtures/bible_extract.txt", encoding="utf-8") as f:
        lines = f.readlines()

    # Join all lines into a single string containing the full file content.
    full_text = "".join(lines)

    baselineChunker = BaselineChunker()
    sample_text = baselineChunker._chunk_text(
        full_text,
        base_meta={},
        document_id=1,
        document_title="The bible",
        page_span=None,
    )

    e2graph_indexer_retriever = E2GraphIndexerRetriever(".cache/cache_E2graph_IndexerRetriever_main")
    e2graph_indexer_retriever.index(sample_text, overlap=baselineChunker.overlap())  # type: ignore
    e2graph_indexer_retriever.print_database()
