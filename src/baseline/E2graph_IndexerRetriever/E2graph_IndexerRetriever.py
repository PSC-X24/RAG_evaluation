import os

from transformers import AutoTokenizer, pipeline

from src.architecture.Chunking import Chunk
from src.architecture.index_retrieve import Database, IndexerRetriever
from src.baseline.E2graph_IndexerRetriever.build_summary_tree import build_tree
from src.baseline.E2graph_IndexerRetriever.extract_graph import BERTExtractor, SpacyExtractor, extract_graph
from src.baseline.E2graph_IndexerRetriever.query import Retriever
from src.baseline.llm import llm_mistral_medium
from src.baseline.tokenizer import tokenizer_mistral_7B


class Summary_tree(Database):
    """A summary tree database structure for storing and retrieving chunks."""

    tree: dict[str, dict] = None  # The summary tree structure, with
    # leaf key in the format of "leaf_{i}"
    # key format for summaries: summary_{level}_{i}

    def build_tree(
        self, text_chunks: list[str], llm: pipeline, tokenizer: AutoTokenizer, length: int, overlap: int, merge_num: int
    ):
        """Build the summary tree from the text chunks."""
        self.tree, execution_time = build_tree(text_chunks, llm, "./cache", tokenizer, length, overlap, merge_num, "en")

    def serialize(self) -> bytes:
        """Serialize the database to a savable binary format."""
        pass

    def deserialize(self, data: bytes):
        """Deserializes the database from a binary format."""
        pass


class Entity_graph(Database):
    """Graph with undirected weighted edge between any two entities that co-occur within the
    same sentence, where the edge weight reflects their sentence-level co-occurrence frequency.
    """

    graph: dict = None  # The entity graph structure.
    index: dict = None  # Mapping from entity to node index in the graph.
    appearance_count: dict = (
        None  # Mapping from entity to its appearance count in the text and each leaf to the entities it contains.
    )

    def build_graph(
        self,
        text_chunks: list[str],
        cache_folder="src//baseline//E2graph_IndexerRetriever//cache",
        nlp=BERTExtractor(),
        use_cache: bool = False,
    ):
        (G, index, appearance_count), execution_time = extract_graph(
            text=text_chunks, cache_folder="src//baseline//E2graph_IndexerRetriever//cache", nlp=nlp, use_cache=False
        )
        self.graph = G
        self.index = index
        self.appearance_count = appearance_count

    def serialize(self) -> bytes:
        """Serialize the database to a savable binary format."""
        pass

    def deserialize(self, data: bytes):
        """Deserialize the database from a binary format."""
        pass


class E2Graph_database(Database):
    """Combine all the databases needed for E2graph IndexerRetriever."""

    def __init__(self, nlp=SpacyExtractor()):
        self.summary_tree = Summary_tree()
        self.entity_graph = Entity_graph()
        self.entity_to_leaf = {}
        self.leaf_to_entity = {}
        self.nlp = nlp

    def __init__(
        self,
        summary_tree: Summary_tree,
        entity_graph: Entity_graph,
        entity_to_leaf: dict,
        leaf_to_entity: dict,
        nlp=SpacyExtractor(),
    ):
        self.summary_tree = summary_tree
        self.entity_graph = entity_graph
        self.entity_to_leaf = entity_to_leaf
        self.leaf_to_entity = leaf_to_entity
        self.nlp = nlp

    def build_database(
        self,
        text_chunks: list[str],
        llm: pipeline,
        tokenizer: AutoTokenizer,
        length: int,
        overlap: int,
        merge_num: int,
        cache_folder="src//baseline//E2graph_IndexerRetriever//cache",
        use_cache=False,
    ):
        self.summary_tree.build_tree(text_chunks, llm, tokenizer, length, overlap, merge_num)
        self.entity_graph.build_graph(text_chunks, cache_folder=cache_folder, nlp=self.nlp, use_cache=use_cache)
        self.entity_to_leaf = self.entity_graph.appearance_count
        self.leaf_to_entity = self.entity_graph.index

    def serialize(self) -> bytes:
        """Serializes the database to a savable binary format."""
        pass

    def deserialize(self, data: bytes):
        """Deserialize the database from a binary format."""
        pass


class E2_graph_IndexerRetriever(IndexerRetriever):
    """Abstract base class for indexing and retrieving data."""

    def __init__(self, database: E2Graph_database = E2Graph_database()):
        self.database: E2Graph_database = database
        self.retriever: Retriever = Retriever(
            cache_tree=self.database.summary_tree.tree,
            G=self.database.entity_graph.graph,
            index=self.database.entity_graph.index,
            appearance_count=self.database.entity_graph.appearance_count,
            nlp=self.database.nlp,
            tokenizer=self.database.summary_tree.tokenizer,
        )

    def index(self, chunks: list[Chunk]):
        """Add the input chunks into its own database.

        Args:
            chunks: The input chunks to be indexed.

        """
        text_chunks = [chunk.content for chunk in chunks]

        llm = llm_mistral_medium()
        tokenizer = tokenizer_mistral_7B()

        self.database.build_database(
            text_chunks,
            llm=llm,
            tokenizer=tokenizer,
            length=0,
            overlap=0,
            merge_num=0,
        )

    def load_database(self, data: bytes):
        """Load the database from serialized data.

        Args:
            data: The serialized database data.

        """
        raise NotImplementedError
        # self.database.deserialize(data)

    def retrieve(self, query: str) -> list[Chunk]:
        """Retrieve in its database according to user query.

        Args:
            query: The query to retrieve data.

        """
        result = self.retriever.query(
            query,
            shortest_path_k=4,
            max_chunk_setting=25,
            debug=True,
        )

        if not isinstance(result, dict):
            raise ValueError("Retriever returned invalid result format.")

        retrieved_chunks = result["chunks"]
        if not retrieved_chunks:
            raise ValueError("No chunks retrieved for the given query.")

        return retrieved_chunks
