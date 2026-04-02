#!/usr/bin/python3


from src.datasets.datasets import load_documents_from_dataset
from src.extensions.Propositions import PropositionExtractor  # noqa: F401
from src.extensions.ReferenceResolver import ReferenceResolver  # noqa: F401
from src.pipelines.E2graphRAG.E2graph_RAG import E2GraphRAG, E2GraphRAGConfig

if __name__ == "__main__":
    print("Testing E2GraphConfig")
    config1 = E2GraphRAGConfig(
        summary_tree_clustering_strategy="entity-normalized",
        use_hyde_dense=True,
        retrieval_start=None,
        use_legacy_query=False,
        use_bm25_support_path_retrieval=False,
        use_reworked_occurrence_scoring=True,
        chunk_as_propositions_list=False,
    )
    config2 = E2GraphRAGConfig(
        summary_tree_clustering_strategy=None,
        use_hyde_dense=True,
        retrieval_start="local",
        use_legacy_query=False,
        use_bm25_support_path_retrieval=False,
        use_reworked_occurrence_scoring=True,
        chunk_as_propositions_list=False,
    )
    rags = config2.generate_rags([config1])
    for rag, can_recycle_cache in rags:
        print(f"Generated RAG with config: {rag.config}, can_recycle_cache={can_recycle_cache}")
    print("Initializing E2GraphRAG...")
    USE_PROPOSITION_EXTRACTOR = False
    rag = E2GraphRAG(
        cache_folder_name="cache_E2graph_RAG_main",
        use_hyde_dense=False,
        retrieval_start="local",
        use_legacy_query=False,
        use_bm25_support_path_retrieval=False,
        use_reworked_occurrence_scoring=False,
        summary_tree_clustering_strategy="entity-normalized",
        chunk_as_propositions_list=USE_PROPOSITION_EXTRACTOR,
    )
    print("Loading documents and initializing RAG index...")
    documents = load_documents_from_dataset(
        "paulgrahamQA",
        refresh_cache=True,
        reference_resolver=None,
        proposition_extractor=PropositionExtractor() if USE_PROPOSITION_EXTRACTOR else None,
        use_legacy_pdf_parser=False,
    )
    rag.initialize_from_documents(documents, authorize_cache_recycling=True)
    # Fake test of the RAG on a custom prompt:
    # question = "What is the main idea of the essay 'Hackers and Painters' by Paul Graham?"
    question = "What is Paul Graham job? I was wondering if he is a book writer or a painter, or a programmer?"
    chunks = rag.retrieved_chunks_for_prompt(question, top_k=5)
    i = 1
    for j, chunk in enumerate(chunks):
        print(f"--- Retrieved Chunk {[i + j for j in range(len(chunk.metadata['leaf_ids']))]} ---")
        i += len(chunk.metadata["leaf_ids"])
        print(f"Metadata: {chunk.metadata}. Content:")
        # print(chunk.content)
        print()
    # dataset = load_dataset("paulgrahamQA")
    # answers = rag.retrieve_dataset(dataset)

    # evaluate_metrics_for_dataset(answers)
