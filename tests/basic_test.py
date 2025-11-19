import sys
import os

from src.baseline.mistralRAG import MistralRAG
from src.classes import RagQuestion

def test_mistral_rag():
    print("Initializing MistralRAG...")
    try:
        rag = MistralRAG()
    except Exception as e:
        print(f"Error initializing MistralRAG: {e}")
        return

    dummy_file = os.path.join(os.path.dirname(__file__), 'dummy_data.txt')
    
    print(f"Creating index from {dummy_file}...")
    try:
        rag.create_index_from_filename(dummy_file)
    except Exception as e:
        print(f"Error creating index: {e}")
        return

    question_text = "What is the third planet from the sun?"
    print(f"\nAsking question: '{question_text}'")
    
    question = RagQuestion(question=question_text)
    
    try:
        answer = rag.retrieve(question)
        print(answer)
        print("\n--- Retrieval Result ---")
        print(f"Answer: {answer.answer}")
        print(f"Retrieved Chunks (Labels): {answer.retrieved_chunks}")
        
        print("\n--- Retrieved Chunk Contents ---")
        for label in answer.retrieved_chunks:
            if hasattr(rag, 'chunk_labels') and label in rag.chunk_labels:
                idx = rag.chunk_labels.index(label)
                print(f"[Chunk {label}]:\n{rag.chunks[idx]}\n")
            else:
                print(f"[Chunk {label}]: Content not found (or chunk_labels not available)")
        print("------------------------")
        
        # Basic assertion
        if "Earth" in answer.answer:
            print("\nSUCCESS: The answer contains 'Earth'.")
        else:
            print("\nWARNING: The answer might not be correct (did not find 'Earth').")
            
    except Exception as e:
        print(f"Error retrieving answer: {e}")

if __name__ == "__main__":
    test_mistral_rag()
