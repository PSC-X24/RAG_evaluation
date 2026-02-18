from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
from transformers import AutoTokenizer, Pipeline

from src.architecture.Chunking import Chunk
from src.architecture.IndexRetrieve import Database, IndexerRetriever
from src.pipelines.baselineChunker import BaselineChunker
from src.pipelines.E2graphRAG.build_summary_tree import build_tree, visualize_summary_tree
from src.pipelines.E2graphRAG.extract_graph import SpacyExtractor, extract_graph
from src.pipelines.E2graphRAG.query import Retriever
from src.pipelines.llm import llm_mistral_medium
from src.pipelines.tokenizer import tokenizer_mistral_7b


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
        recycle_cache=False,
    ):
        """Build the summary tree from the text chunks."""
        print("Building summary tree...")
        result, execution_time = build_tree(
            text_chunks, llm, tokenizer, overlap, merge_num, strategy=strategy, recycle_cache=recycle_cache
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
        nlp=SpacyExtractor(),
        use_cache: bool = False,
    ):
        (G, index, appearance_count), execution_time = extract_graph(text=text_chunks, nlp=nlp, use_cache=use_cache)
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

    def __init__(self, nlp=SpacyExtractor()):
        self.summary_tree = SummaryTree()
        self.entity_graph = EntityGraph()
        self.entity_to_leaf = {}
        self.leaf_to_entity = {}
        self.nlp = nlp

    def build_database(
        self,
        text_chunks: list[str],
        llm: Any,
        tokenizer: AutoTokenizer,
        overlap: int,
        merge_num: int,
        strategy: str,
        use_cache=False,
    ):
        self.summary_tree.build_summary_tree(
            text_chunks, llm, tokenizer, overlap, merge_num, strategy=strategy, recycle_cache=use_cache
        )
        self.entity_graph.build_graph(text_chunks, nlp=self.nlp, use_cache=use_cache)
        self.entity_to_leaf = self.entity_graph.appearance_count
        self.leaf_to_entity = self.entity_graph.index

    def serialize(self) -> bytes:
        """Serialize the database to a savable binary format."""
        raise NotImplementedError("Serialization not implemented for E2Graph_database.")

    def deserialize(self, data: bytes):
        """Deserialize the database from a binary format."""
        raise NotImplementedError("Deserialization not implemented for E2Graph_database.")


class E2GraphIndexerRetriever(IndexerRetriever):
    """Abstract base class for indexing and retrieving data."""

    def __init__(
        self, database: E2GraphDatabase = E2GraphDatabase(), summary_tree_clustering_strategy: str = "document"
    ):
        self.llm = llm_mistral_medium()
        self.tokenizer = tokenizer_mistral_7b()
        self.database: E2GraphDatabase = database
        self.strategy = summary_tree_clustering_strategy
        self.retriever = None  # type: ignore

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
        self.retriever: Retriever = Retriever(
            cache_tree=self.database.summary_tree.tree,  # type: ignore
            G=self.database.entity_graph.graph,  # type: ignore
            index=self.database.entity_graph.index,
            appearance_count=self.database.entity_graph.appearance_count,  # type: ignore
            nlp=self.database.nlp,
            tokenizer=self.tokenizer,
        )

    def index(self, chunks: list[Chunk], overlap: int, authorize_cache_recycling: bool = False):
        """Add the input chunks into its own database.

        Args:
            chunks: The input chunks to be indexed.
            overlap: The number of tokens to overlap between chunks.

        """
        text_chunks = [chunk.content for chunk in chunks]

        self.database.build_database(
            text_chunks,
            llm=self.llm,
            tokenizer=self.tokenizer,
            overlap=overlap,
            merge_num=16,
            use_cache=authorize_cache_recycling,
            strategy=self.strategy,
        )

        self.initialize_retriever()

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

        return retrieved_chunks


if __name__ == "__main__":
    nb_of_lines = 20

    with open(
        "src//baseline//E2graph_IndexerRetriever//test_chunks//bible_extract.txt",
        encoding="utf-8",
    ) as f:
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

    database = E2GraphDatabase()
    e2graph_indexer_retriever = E2GraphIndexerRetriever(database)
    e2graph_indexer_retriever.index(sample_text, overlap=baselineChunker.overlap())  # type: ignore
    e2graph_indexer_retriever.print_database()
