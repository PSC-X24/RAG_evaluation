from __future__ import annotations

import os
from pathlib import Path
from time import time

import matplotlib.pyplot as plt
import networkx as nx

from src.components.chunking import tokenizer_mistral_7b
from src.core.architecture.chunking import Chunk
from src.core.architecture.index_retrieve import Database, IndexerRetriever
from src.pipelines.e2graph_rag.extract_graph import Extractor, SpacyExtractor, extract_graph
from src.pipelines.e2graph_rag.query import Retriever


class EntityGraph(Database):
    """Entity co-occurrence graph with per-sentence edges."""

    graph: nx.Graph | None = None
    index: dict | None = None
    appearance_count: dict | None = None

    def build_graph(
        self,
        text_chunks: list[str],
        cache_folder: str,
        nlp: Extractor | None = None,
        use_cache: bool = False,
    ):
        if nlp is None:
            # Lazy-init: avoid loading / downloading spaCy model at import time.
            nlp = SpacyExtractor()
        (G, index, appearance_count), _ = extract_graph(
            text=text_chunks, nlp=nlp, cache_folder=cache_folder, use_cache=use_cache
        )
        self.graph = G
        self.index = index
        self.appearance_count = appearance_count

    def serialize(self) -> bytes:
        raise NotImplementedError

    def deserialize(self, data: bytes):
        raise NotImplementedError


class LeafStore(Database):
    """Flat dict of leaves: ``leaf_i`` -> ``{"text": str, "children": None, "parent": None}``.

    Replaces the former summary tree in the embedding-less pipeline: we index
    the chunks directly as leaves, without any LLM-generated summaries.
    """

    tree: dict[str, dict] | None = None

    def build(self, text_chunks: list[str]) -> None:
        self.tree = {
            f"leaf_{i}": {"text": text, "children": None, "parent": None}
            for i, text in enumerate(text_chunks)
        }

    def serialize(self) -> bytes:
        raise NotImplementedError

    def deserialize(self, data: bytes):
        raise NotImplementedError


class E2GraphDatabase(Database):
    """Combine the leaf store and the entity graph needed for retrieval."""

    def __init__(self, cache_folder: str, nlp: Extractor | None = None):
        self.leaf_store = LeafStore()
        self.entity_graph = EntityGraph()
        self.entity_to_leaf: dict = {}
        self.leaf_to_entity: dict = {}
        self.nlp = nlp
        self.cache_folder = cache_folder

    @property
    def summary_tree(self) -> LeafStore:
        return self.leaf_store

    def build_database(self, text_chunks: list[str], use_cache: bool = False):
        timer = time()
        self.leaf_store.build(text_chunks)
        print(f"Leaf store built with {len(text_chunks)} leaves in {time() - timer:.2f}s. Building entity graph...")
        timer2 = time()
        self.entity_graph.build_graph(text_chunks, nlp=self.nlp, cache_folder=self.cache_folder, use_cache=use_cache)
        print(f"Entity graph built in {time() - timer2:.2f}s.")
        self.entity_to_leaf = self.entity_graph.appearance_count
        self.leaf_to_entity = self.entity_graph.index
        print(f"Database build complete in {time() - timer:.2f}s.")

    def serialize(self) -> bytes:
        raise NotImplementedError

    def deserialize(self, data: bytes):
        raise NotImplementedError


class E2GraphIndexerRetriever(IndexerRetriever):
    """Embedding-less E2Graph indexer/retriever.

    Builds an entity co-occurrence graph from the input chunks and performs
    graph-based retrieval (path / local / occurrence). No summary tree,
    FAISS index, embeddings, or HyDE is used.
    """

    def __init__(
        self,
        cache_folder_name: str,
        retrieval_start: str,
        use_bm25_support_path_retrieval: bool = False,
        use_reworked_occurrence_scoring: bool = False,
    ):
        self.tokenizer = tokenizer_mistral_7b()
        if os.path.isabs(cache_folder_name):
            self.cache_folder = cache_folder_name
        else:
            project_root = Path(__file__).resolve().parents[3]
            self.cache_folder = str(project_root / cache_folder_name)
        self.database: E2GraphDatabase = E2GraphDatabase(cache_folder=self.cache_folder)
        self.retriever: Retriever | None = None
        self.retrieval_start = retrieval_start
        self.use_bm25_support_path_retrieval = use_bm25_support_path_retrieval
        self.use_reworked_occurrence_scoring = use_reworked_occurrence_scoring
        self.use_cache = False

    def print_database(self):
        nx.draw(self.database.entity_graph.graph, with_labels=True)  # type: ignore
        plt.show()

    def initialize_retriever(self):
        """Initialize the retriever with the current database."""
        nlp = self.database.nlp or SpacyExtractor()
        self.retriever = Retriever(
            cache_tree=self.database.leaf_store.tree,  # type: ignore
            G=self.database.entity_graph.graph,  # type: ignore
            index=self.database.entity_graph.index,
            appearance_count=self.database.entity_graph.appearance_count,  # type: ignore
            nlp=nlp,
            tokenizer=self.tokenizer,
            retrieval_start=self.retrieval_start,
            use_bm25_support_path_retrieval=self.use_bm25_support_path_retrieval,
            use_reworked_occurrence_scoring=self.use_reworked_occurrence_scoring,
        )

    def index(self, chunks: list[Chunk], overlap: int, authorize_cache_recycling: bool = False):
        """Build the entity graph from the chunks; no summarisation is performed."""
        self.use_cache = authorize_cache_recycling
        text_chunks = [chunk.content for chunk in chunks]
        self.database.build_database(text_chunks, use_cache=authorize_cache_recycling)
        timer = time()
        print("Initializing retriever with the built database...")
        self.initialize_retriever()
        print(f"Retriever initialized in {time() - timer:.2f}s.")

    def load_database(self, data: bytes):
        raise NotImplementedError

    def retrieve(self, query: str, top_k: int = 25) -> list[Chunk]:
        if self.retriever is None:
            raise ValueError("Retriever not initialized. Call index() first.")
        result = self.retriever.query(query, debug=False, shortest_path_k=4, max_chunk_setting=top_k)
        if not isinstance(result, dict):
            raise ValueError("Retriever returned invalid result format.")
        retrieved_chunks = result["chunks"]
        if not retrieved_chunks:
            raise ValueError("No chunks retrieved for the given query.")
        return retrieved_chunks
