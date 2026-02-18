from src.architecture.RAG import RAG
from src.pipelines.baselineChunker import BaselineChunker
from src.pipelines.E2graphRAG.E2graph_IndexerRetriever import E2GraphIndexerRetriever
from src.pipelines.mistralInference import MistralInference


class E2GraphRAG(RAG):
    """E2graph RAG implementation using BaselineChunker, E2graph_IndexerRetriever, and a placeholder Inference."""

    def __init__(self, summary_tree_clustering_strategy: str = "document"):
        """
        summary_tree_clustering_strategy can be:
            "document" for natural E2Graph clustering,
            "k-means" for embedding K-means,
            "k-clusters" for embedding constrained k-means (slow),
            "entity" for Spacy entity-based, BM25 clustering,
            "entity-normalized" for similar clustering; but with added normalization of BM25 vectors to reduce scale differences between chunks.
        """
        chunker = BaselineChunker()
        indexer = E2GraphIndexerRetriever(summary_tree_clustering_strategy=summary_tree_clustering_strategy)
        inference = MistralInference()
        super().__init__(chunker, indexer, inference)
