# RAG Evaluation Framework

A simple framework for evaluating RAG (Retrieval-Augmented Generation) systems.

## Quick Start

### Installation Tutorial

**Step 1: Clone and Setup**
```bash
# Clone the repository
git clone <repository-url>
cd RAG_evaluation

# Create virtual environment
python3 -m venv env

# Activate virtual environment
source env/bin/activate  # On macOS/Linux
# OR
env\Scripts\activate    # On Windows
```

**Step 2: Install Dependencies**
```bash
# Install required packages
pip install -r requirements.txt
```

### 2. API Keys
Create a `.env` file with your Mistral API key:
```
MISTRAL_API_KEY=your_api_key_here
```
Get your API key from: https://console.mistral.ai/api-keys

### 3. Download Datasets
Requires a hf token with read access to laive collections.
```bash
pip install huggingface_hub
hf auth login
hf download laive/paulgrahamQA --repo-type=dataset --local-dir ./data/
hf download laive/financeQA --repo-type=dataset --local-dir ./data/
```

### 4. Run
```bash
python main.py
```

## Usage

The framework provides a simple interface for evaluating RAG systems:

- **Datasets**: Load evaluation datasets with questions and answers
- **RAG Systems**: Implement and test different RAG architectures  
- **Evaluation**: Compare RAG performance across different datasets

## Project Structure

```
src/
├── baseline/          # RAG implementations
├── datasets/          # Dataset loading utilities
├── evaluation/        # Evaluation metrics
└── utils/            # Configuration and utilities
```

## Data API Explaination
### 1\. Source Data (Corpus)

These classes represent the raw knowledge base that the RAG system will index.

  * **`Document`**: Represents a complete source document (e.g., a PDF, a text file). It contains the full content (`complete_content`), metadata (`title`, `id`, `description`), and a pre-divided list of its pages (`pages_content`).
  * **`DocumentChunk`**: Represents a single, indexable piece of a `Document`. This is the fundamental unit of retrieval. It links back to its parent `Document` via `document_id` and `document_title` and contains the `text_content` that will be vectorized and stored.

### 2\. Base Q\&A Objects

These are the simplest, most fundamental question and answer objects.

  * **`RagQuestion`**: A basic wrapper for a question string.
  * **`RagAnswer`**: A basic container for a RAG system's output, holding the generated `answer` (str) and the list of `retrieved_chunks` (list of str). It can optionally hold retrieval `Scores`.

### 3\. Evaluation Dataset (Ground Truth)

These classes extend the base Q\&A objects to build a "ground truth" test set. This is the *input* for the evaluation.

  * **`ValidationScores`**: A helper model nested within `RagDatasetQuestion`. It stores human or AI-generated scores assessing the *quality of the question itself* (e.g., clarity, relevance).
  * **`RagDatasetQuestion` (inherits from `RagQuestion`)**: This is the core "test case." It extends `RagQuestion` with critical ground truth information:
      * `answer`: The *expected* or *ideal* answer.
      * `relevant_chunks`: A list of the *expected* chunk IDs that the RAG *should* retrieve to answer the question.
      * `id`: A unique identifier for the test case.
      * `context`: The original context used to generate the question.
      * `validation_scores`: An instance of `ValidationScores`.
  * **`RagDataset`**: The complete evaluation dataset. It's a container holding metadata (name, version, description) and a dictionary of `RagDatasetQuestion` objects, keyed by their `id`.

### 4\. Evaluation Results (RAG Output)

These classes store the *actual* output from a RAG pipeline when run against a `RagDataset`. This is the *output* of the evaluation.

  * **`Scores`**: A helper model nested within `RagAnswer` (and thus `RagDatasetAnswer`). It is a container for *retrieval metrics* (e.g., `precision`, `recall`, `ndcg`) that are calculated by comparing expected vs. actual retrieved chunks.
  * **`RagDatasetAnswer` (inherits from `RagAnswer`)**: This object stores the RAG's *actual* response to a *specific* `RagDatasetQuestion`. It extends `RagAnswer` by:
      * Adding `question_id` to link it back to the `RagDatasetQuestion` it answered.
      * Adding `relevant_chunks` (copied from the question) to facilitate direct comparison with `retrieved_chunks` for scoring.
  * **`RagDatasetAnswers`**: A container that aggregates all `RagDatasetAnswer` objects for a *single* `RagDataset`. It's essentially a dictionary of answers, keyed by `question_id`.
  * **`RagDatasetResults`**: The top-level report object. It stores metadata about the RAG pipeline (`rag_name`, `version`) and a dictionary of `RagDatasetAnswers` objects, keyed by `dataset_name`. This allows a single report to contain results from multiple dataset evaluations.

-----

## Abstract Interface Summary

  * **`RAG` (ABC)**: This is the abstract base class that defines the contract for any RAG pipeline implementation. It ensures that all RAG systems adhere to a standard interface for indexing and retrieval.
      * `create_index_...()`: Abstract methods for creating the retrieval index from various sources (files, directories, datasets).
      * `retrieve(question: RagQuestion)`: The method for a simple, single Q\&A operation.
      * `retrieve_dataset(dataset: RagDataset)`: The core evaluation method. It must take a `RagDataset`, iterate through its questions, and return a `RagDatasetAnswers` object containing the pipeline's responses.
