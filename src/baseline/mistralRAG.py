#!/usr/bin/env python3
"""
Implements the Basic Mistral RAG
implementation from: https://docs.mistral.ai/guides/rag/
"""
from src.classes import (
    RAG,
    RagAnswer,
    RagQuestion,
    RagDataset,
    RagDatasetAnswers,
    RagDatasetAnswer,
    Document,
)
from typing import List, override
from mistralai import Mistral
import numpy as np
import faiss
import os
from datetime import datetime
from dotenv import load_dotenv
from rich.console import Console
from src.datasets.datasets import load_dataset, load_documents_from_dataset

load_dotenv()


class MistralRAG(RAG):
    name: str = "MistralRAG"
    version: str = "1.0.0"

    def __init__(self, k: int = 5, chunks: List[str] = [], chunk_size: int = 2048):
        if "MISTRAL_API_KEY" not in os.environ:
            raise ValueError(
                "MISTRAL_API_KEY environment variable is not set. "
                "Please set your Mistral API key before initializing MistralRAG. "
                "You can either:\n"
                "1. Set it as an environment variable: export MISTRAL_API_KEY='your_api_key_here'\n"
                "2. Create a .env file in the project root with: MISTRAL_API_KEY=your_api_key_here"
            )
        api_key = os.environ["MISTRAL_API_KEY"]
        self.k = k
        self.client = Mistral(api_key=api_key)
        self.chunks: List[str] = chunks
        self.chunk_size: int = chunk_size
        self.index = None

        from src.utils.config import get_config

        config = get_config()
        self.embedding_batch_size = config.get("api", {}).get("embedding_batch_size", 10)

    def get_text_embedding(self, input):
        """Get embedding for a single text input."""
        embeddings_batch_response = self.client.embeddings.create(model="mistral-embed", inputs=[input])
        return embeddings_batch_response.data[0].embedding

    def get_text_embeddings_batch(self, inputs: List[str], batch_size: int = None) -> List[List[float]]:
        """
        Get embeddings for multiple text inputs in batches to avoid rate limits.

        Args:
            inputs: List of text strings to embed
            batch_size: Number of texts to process in each batch (default: 10)

        Returns:
            List of embedding vectors
        """
        all_embeddings = []

        # Use configured batch size if not specified
        if batch_size is None:
            batch_size = self.embedding_batch_size

        # Process inputs in batches
        for i in range(0, len(inputs), batch_size):
            batch = inputs[i : i + batch_size]

            try:
                embeddings_batch_response = self.client.embeddings.create(model="mistral-embed", inputs=batch)

                # Extract embeddings from the response
                batch_embeddings = [data.embedding for data in embeddings_batch_response.data]
                all_embeddings.extend(batch_embeddings)


            except Exception as e:
                # Add zero embeddings for failed batch to maintain indexing
                all_embeddings.extend([[0.0] * 1024] * len(batch))  # mistral-embed dimension is 1024

        return all_embeddings

    @override
    def create_index(self) -> None:
        """Create index from the current chunks."""
        if not self.chunks:
            raise ValueError("No chunks available. Please load documents first.")

        # Use batching to get embeddings for all chunks at once
        text_embeddings = self.get_text_embeddings_batch(self.chunks)
        text_embeddings = np.array(text_embeddings)

        if self.index is None:
            d: int = text_embeddings.shape[1]
            self.index = faiss.IndexFlatL2(d)

        self.index.add(text_embeddings)

    @override
    def create_index_from_filename(self, filename: str) -> None:
        """Create the index from the filename"""
        with open(filename, "r", encoding="utf-8") as file:
            text = file.read()

        self.chunk_size = 2048
        self.chunks = [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        self.chunk_labels = [f"{filename}.{i}" for i in range(len(self.chunks))]

        self.create_index()

    @override
    def create_index_from_directory(self, directory_name: str) -> None:
        """Create the index from files in a directory"""

        if not os.path.exists(directory_name):
            raise ValueError(f"Directory {directory_name} not found.")


        # Get all text files from the directory
        text_extensions = {
            ".txt",
            ".md",
            ".py",
            ".js",
            ".html",
            ".css",
            ".json",
            ".xml",
            ".csv",
        }
        files_to_process = []

        for filename in os.listdir(directory_name):
            file_path = os.path.join(directory_name, filename)
            if os.path.isfile(file_path):
                file_ext = os.path.splitext(filename)[1].lower()
                if file_ext in text_extensions:
                    files_to_process.append((filename, file_path))

        if not files_to_process:
            raise ValueError(f"No text files found in directory: {directory_name}")


        # Process each file and create chunks
        self.chunks = []
        self.chunk_labels = []
        chunk_id = 0

        for filename, file_path in files_to_process:
            try:
                # Read file content
                with open(file_path, "r", encoding="utf-8") as file:
                    content = file.read()

                if not content.strip():
                    continue

                # Create chunks from file content
                file_chunks = [content[i : i + self.chunk_size] for i in range(0, len(content), self.chunk_size)]

                for chunk_text in file_chunks:
                    if chunk_text.strip():  # Only add non-empty chunks
                        self.chunks.append(chunk_text)
                        label = f"{filename}.{chunk_id}"
                        self.chunk_labels.append(label)
                        chunk_id += 1


            except Exception as e:
                continue

        if not self.chunks:
            raise ValueError(f"No valid content found in any files in directory: {directory_name}")


        self.create_index()

    def _create_index_from_documents(self, documents: List[Document]) -> None:
        """Internal method to create index from Documents objects"""
        # Extract text content from all documents and create chunks with labels
        self.chunks = []
        self.chunk_labels = []
        chunk_id = 0

        for doc in documents:
            if hasattr(doc, "_page_numbers") and doc._page_numbers and doc.pages_content:
                # If we have page numbers and page content, create chunks per page
                for page_idx, page_content in enumerate(doc.pages_content):
                    # Create chunks from this page
                    page_chunks = [page_content[i : i + self.chunk_size] for i in range(0, len(page_content), self.chunk_size)]

                    for chunk_text in page_chunks:
                        if chunk_text.strip():  # Only add non-empty chunks
                            self.chunks.append(chunk_text)
                            # Use the actual page number
                            page_number = doc._page_numbers[page_idx]
                            label = f"{doc.id}.{page_number}"
                            self.chunk_labels.append(label)
                            chunk_id += 1
            else:
                # Fallback: create chunks from complete content
                doc_chunks = [doc.complete_content[i : i + self.chunk_size] for i in range(0, len(doc.complete_content), self.chunk_size)]

                for chunk_text in doc_chunks:
                    if chunk_text.strip():  # Only add non-empty chunks
                        self.chunks.append(chunk_text)
                        label = f"{doc.id}.0"
                        self.chunk_labels.append(label)
                        chunk_id += 1

        self.create_index()

    @override
    def create_index_from_dataset(self, dataset_name: str) -> None:
        """Create the index from a dataset by name"""

        # Load documents from the dataset
        documents = load_documents_from_dataset(dataset_name=dataset_name, verbose=False)

        if not documents:
            raise ValueError(f"No documents found in dataset: {dataset_name}")

        # Create index from documents using internal method
        self._create_index_from_documents(documents)

    def run_mistral(self, user_message, model="mistral-medium"):
        messages = [{"role": "user", "content": user_message}]
        chat_response = self.client.chat.complete(model=model, messages=messages)
        return chat_response.choices[0].message.content

    @override
    def retrieve(self, question: RagQuestion) -> RagAnswer:
        question_embeddings = self.get_text_embedding(question.question)
        question_embeddings = np.array([question_embeddings])

        # Get top_k from RAG-specific config, fallback to global config
        top_k = self.k
        D, I = self.index.search(question_embeddings, k=top_k)  # distance, index
        retrieved_chunk = list(set([self.chunks[i] for i in I.tolist()[0]]))

        # Get the labels of the retrieved chunks
        retrieved_labels = list(set([self.chunk_labels[i] for i in I.flatten().tolist()]))

        prompt = f"""
        Context information is below.
        ---------------------
        {retrieved_chunk}
        ---------------------
        Given the context information and not prior knowledge, answer the query.
        Query: {question}
        Answer:
        """

        # response = self.run_mistral(prompt)
        response = ""

        ragAnswer = RagAnswer(answer=response, retrieved_chunks=retrieved_labels, k=top_k)
        return ragAnswer

    def retrieve_questions_batch(self, questions: List[RagQuestion], batch_size: int = None) -> List[RagAnswer]:
        """
        Retrieve answers for multiple questions in batches to optimize API calls.

        Args:
            questions: List of RagQuestion objects
            batch_size: Number of questions to process in each batch

        Returns:
            List of RagAnswer objects in the same order as input questions
        """
        all_answers = []

        # Use configured batch size if not specified
        if batch_size is None:
            batch_size = self.embedding_batch_size

        # Process questions in batches
        for i in range(0, len(questions), batch_size):
            batch_questions = questions[i : i + batch_size]

            # Get embeddings for all questions in this batch
            question_texts = [q.question for q in batch_questions]
            question_embeddings = self.get_text_embeddings_batch(question_texts)

            # Process each question in the batch
            for j, (question, embedding) in enumerate(zip(batch_questions, question_embeddings)):
                try:
                    question_embedding = np.array([embedding])

                    # Get top_k from RAG-specific config, fallback to global config
                    # top_k = (
                    #     self.config.get("rags", {})
                    #     .get("MistralRAG", {})
                    #     .get(
                    #         "top_k",
                    #         self.config.get("rag", {}).get("max_retrieved_chunks", 2),
                    #     )
                    # )
                    top_k = self.k
                    D, I = self.index.search(question_embedding, k=top_k)  # distance, index
                    retrieved_chunk = list(set([self.chunks[idx] for idx in I.tolist()[0]]))

                    # Get the labels of the retrieved chunks
                    retrieved_labels = list(set([self.chunk_labels[idx] for idx in I.flatten().tolist()]))

                    prompt = f"""
                    Context information is below.
                    ---------------------
                    {retrieved_chunk}
                    ---------------------
                    Given the context information and not prior knowledge, answer the query.
                    Query: {question}
                    Answer:
                    """

                    response = self.run_mistral(prompt)

                    rag_answer = RagAnswer(answer=response, retrieved_chunks=retrieved_labels, k=top_k)
                    all_answers.append(rag_answer)

                except Exception as e:
                    # Create a default answer for failed questions
                    all_answers.append(RagAnswer(answer=f"Error: {str(e)}", retrieved_chunks=[], k=top_k))


        return all_answers

    @override
    def retrieve_dataset(self, dataset: RagDataset) -> RagDatasetAnswers:
        """Responds to every question in the dataset using batched processing"""

        # Extract questions in order
        question_items = list(dataset.questions.items())
        question_ids = [item[0] for item in question_items]
        questions = [item[1] for item in question_items]

        # Get all answers in batches
        answers_list = self.retrieve_questions_batch(questions)

        # Convert back to dictionary format
        answers = {}
        for question_id, answer in zip(question_ids, answers_list):
            # Get relevant_chunks from the dataset question if available
            relevant_chunks = []
            if question_id in dataset.questions:
                relevant_chunks = getattr(dataset.questions[question_id], "relevant_chunks", []) or []
            # Handle missing retrieved_chunks
            retrieved_chunks = getattr(answer, "retrieved_chunks", []) or []
            dataset_answer = RagDatasetAnswer(
                member_of_dataset=dataset.dataset_name,
                question_id=question_id,
                answer=answer.answer,
                retrieved_chunks=retrieved_chunks,
                relevant_chunks=relevant_chunks,
            )
            answers[question_id] = dataset_answer


        return RagDatasetAnswers(
            dataset_name=dataset.dataset_name,
            timestamp=datetime.now().isoformat(),
            answers=answers,
        )


if __name__ == "__main__":
    from rich.console import Console
    from src.datasets.datasets import load_dataset

    console = Console()
    dataset_name = "paulgrahamQA"

    dataset = load_dataset(dataset_name)
    if not dataset:
        console.print(f"[red]Failed to load dataset: {dataset_name}[/red]")
        exit(1)

    try:
        mistralRAG = MistralRAG()
        console.print("MistralRAG initialized successfully")
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        console.print("\nTo run this script, you need to:")
        console.print("1. Get a Mistral API key from https://console.mistral.ai/")
        console.print("2. Set the API key using one of these methods:")
        console.print("   Option A: Set environment variable:")
        console.print("     export MISTRAL_API_KEY='your_api_key_here'")
        console.print("   Option B: Create a .env file in the project root with:")
        console.print("     MISTRAL_API_KEY=your_api_key_here")
        console.print("3. Run the script again")
        exit(1)

    # Create index from dataset
    console.print(f"[blue]Creating index from dataset: {dataset_name}[/blue]")
    mistralRAG.create_index_from_dataset(dataset_name)

    try:
        dataset_answers = mistralRAG.retrieve_dataset(dataset)
    except Exception as e:
        console.print(f"[red]Failed to retrieve dataset: {e}[/red]")
        exit(1)

    from src.utils.display import display_rag_demo_results

    display_rag_demo_results(dataset, dataset_answers, mistralRAG.name)
