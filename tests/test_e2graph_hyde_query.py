from unittest.mock import MagicMock

import numpy as np

from src.pipelines.e2graph_rag.query import Retriever


def _make_retriever(use_hyde: bool) -> Retriever:
    retriever = Retriever.__new__(Retriever)
    retriever.use_hyde = use_hyde
    retriever._hyde = None
    retriever.embedder = MagicMock()
    retriever.faiss_index = MagicMock()
    return retriever


def test_faiss_query_hyde_embeds_hypothetical_docs_as_search_document():
    retriever = _make_retriever(use_hyde=True)
    retriever.embedder.encode.return_value = np.array([[1.0, 3.0], [3.0, 5.0]], dtype=float)
    retriever.faiss_index.search.return_value = (np.array([[0.0]]), np.array([[1]]))

    hyde_instance = MagicMock()
    hyde_instance.augment.return_value = ["original question", "doc one", "doc two"]
    retriever._hyde = hyde_instance

    retriever.faiss_query("original question", top_k=4)

    retriever.embedder.encode.assert_called_once_with(
        ["doc one", "doc two"],
        batch_size=32,
        input_type="search_document",
    )

    args, kwargs = retriever.faiss_index.search.call_args
    np.testing.assert_allclose(args[0], np.array([[2.0, 4.0]], dtype=float))
    assert kwargs == {"k": 4}


def test_faiss_query_hyde_falls_back_to_search_query_when_no_hypothetical_docs():
    retriever = _make_retriever(use_hyde=True)
    retriever.embedder.encode.return_value = np.array([0.7, 0.9], dtype=float)
    retriever.faiss_index.search.return_value = (np.array([[0.0]]), np.array([[1]]))

    hyde_instance = MagicMock()
    hyde_instance.augment.return_value = ["original question", "", "   "]
    retriever._hyde = hyde_instance

    retriever.faiss_query("original question", top_k=2)

    retriever.embedder.encode.assert_called_once_with("original question", input_type="search_query")

    args, kwargs = retriever.faiss_index.search.call_args
    np.testing.assert_allclose(args[0], np.array([[0.7, 0.9]], dtype=float))
    assert kwargs == {"k": 2}


def test_faiss_query_without_hyde_uses_search_query():
    retriever = _make_retriever(use_hyde=False)
    retriever.embedder.encode.return_value = np.array([1.2, 3.4], dtype=float)
    retriever.faiss_index.search.return_value = (np.array([[0.0]]), np.array([[1]]))

    retriever.faiss_query("plain query", top_k=3)

    retriever.embedder.encode.assert_called_once_with("plain query", input_type="search_query")

    args, kwargs = retriever.faiss_index.search.call_args
    np.testing.assert_allclose(args[0], np.array([[1.2, 3.4]], dtype=float))
    assert kwargs == {"k": 3}
