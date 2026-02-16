from src.architecture.RAG import RAG
from src.pipelines.baselineChunker import BaselineChunker
from src.pipelines.E2graphRAG.E2graph_IndexerRetriever import E2_graph_IndexerRetriever
from src.pipelines.mistralInference import MistralInference


class E2GraphRAG(RAG):
    """E2graph RAG implementation using BaselineChunker, E2graph_IndexerRetriever, and a placeholder Inference."""

    def __init__(self):
        chunker = BaselineChunker()
        indexer = E2_graph_IndexerRetriever()
        inference = MistralInference()
        super().__init__(chunker, indexer, inference)
