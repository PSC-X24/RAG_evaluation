#!/usr/bin/python3
from src.datasets.datasets import load_documents_from_dataset
from src.pipelines.e2graph_rag import E2GraphRAG

if __name__ == "__main__":
    print("Initializing E2GraphRAG...")
    rag = E2GraphRAG(
        cache_folder_name=".cache/cache_E2graph_RAG_main",
        retrieval_start="local",
        use_bm25_support_path_retrieval=False,
        use_reworked_occurrence_scoring=False,
    )
    print("Loading documents and initializing RAG index...")
    documents = load_documents_from_dataset(
        "paulgrahamQA",
        refresh_cache=True,
        use_legacy_pdf_parser=False,
    )
    rag.initialize_from_documents(documents, authorize_cache_recycling=True)
    question = (
        "What is Paul Graham job? I was wondering if he is a book writer or a painter, or a programmer?"
    )
    chunks = rag.retrieved_chunks_for_prompt(question, top_k=5)
    i = 1
    for j, chunk in enumerate(chunks):
        print(f"--- Retrieved Chunk {[i + j for j in range(len(chunk.metadata['leaf_ids']))]} ---")
        i += len(chunk.metadata["leaf_ids"])
        print(f"Metadata: {chunk.metadata}. Content:")
        print()
