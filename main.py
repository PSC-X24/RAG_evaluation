#!/usr/bin/python3


from src.pipelines.E2graphRAG.E2graph_RAG import E2GraphRAG
from src.datasets.datasets import load_documents_from_dataset

if __name__ == "__main__":
    rag = E2GraphRAG()

    documents = load_documents_from_dataset("paulgrahamQA")
    rag.initialize_from_documents(documents, authorize_cache_recycling=True)
    # Fake test of the RAG on a custom prompt:
    question = (
        "What is the main idea of the essay 'Hackers and Painters' by Paul Graham?"
    )
    chunks = rag.retrieved_chunks_for_prompt(question, top_k=3)
    for i, chunk in enumerate(chunks):
        print(f"--- Retrieved Chunk {i + 1} ---")
        print(chunk.content)
        print()
    # dataset = load_dataset("paulgrahamQA")
    # answers = rag.retrieve_dataset(dataset)

    # evaluate_metrics_for_dataset(answers)
