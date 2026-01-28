from src.architecture.RAG import RAG
from src.baseline.baselineChunker import BaselineChunker
from src.baseline.E2graph_IndexerRetriever.E2graph_IndexerRetriever import E2_graph_IndexerRetriever
from src.baseline.mistralInference import MistralInference


class E2GraphRAG(RAG):
    """E2graph RAG implementation using BaselineChunker, E2graph_IndexerRetriever, and a placeholder Inference."""

    def __init__(self):
        chunker = BaselineChunker()
        indexer = E2_graph_IndexerRetriever()
        inference = MistralInference()
        super().__init__(chunker, indexer, inference)
