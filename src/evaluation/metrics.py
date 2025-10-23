"""
retrieval_metrics/metrics.py
Core retrieval metric functions for RAG evaluation (string ID compatible).

This module provides standard information retrieval metrics for evaluating
RAG system performance. All metrics work with string-based chunk IDs and
handle edge cases gracefully.
"""

from typing import List, Set
import math


def precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Calculate Precision@k for retrieval evaluation.

    Precision@k measures the fraction of retrieved documents that are relevant
    among the top-k retrieved documents.

    Args:
        retrieved: List of retrieved document/chunk IDs in order of retrieval
        relevant: Set of relevant document/chunk IDs
        k: Number of top documents to consider

    Returns:
        float: Precision@k score between 0.0 and 1.0

    Formula:
        Precision@k = |relevant ∩ retrieved[:k]| / |retrieved[:k]|

    Examples:
        >>> precision_at_k(["1.1", "2.1", "1.2"], {"1.1", "1.2"}, 2)
        0.5  # 1 relevant out of 2 retrieved
        >>> precision_at_k(["1.1", "1.2"], {"1.1", "1.2"}, 2)
        1.0  # All retrieved are relevant
    """
    if k == 0:
        return 0.0
    retrieved_at_k = retrieved[:k]
    if not retrieved_at_k:
        return 0.0
    is_relevant = [doc_id in relevant for doc_id in retrieved_at_k]
    return sum(is_relevant) / len(retrieved_at_k)


def recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Calculate Recall@k for retrieval evaluation.

    Recall@k measures the fraction of relevant documents that were retrieved
    among the top-k retrieved documents.

    Args:
        retrieved: List of retrieved document/chunk IDs in order of retrieval
        relevant: Set of relevant document/chunk IDs
        k: Number of top documents to consider

    Returns:
        float: Recall@k score between 0.0 and 1.0

    Formula:
        Recall@k = |relevant ∩ retrieved[:k]| / |relevant|

    Examples:
        >>> recall_at_k(["1.1", "2.1"], {"1.1", "1.2"}, 2)
        0.5  # 1 out of 2 relevant documents retrieved
        >>> recall_at_k(["1.1", "1.2"], {"1.1", "1.2"}, 2)
        1.0  # All relevant documents retrieved
    """
    if not relevant:
        return 1.0 if not retrieved[:k] else 0.0
    retrieved_at_k = retrieved[:k]
    intersection = len(set(retrieved_at_k) & relevant)
    return intersection / len(relevant)


def f1_score(precision: float, recall: float) -> float:
    """
    Calculate F1 score from precision and recall.

    F1 score is the harmonic mean of precision and recall, providing a
    balanced measure between the two metrics.

    Args:
        precision: Precision score (0.0 to 1.0)
        recall: Recall score (0.0 to 1.0)

    Returns:
        float: F1 score between 0.0 and 1.0

    Formula:
        F1 = 2 * (precision * recall) / (precision + recall)

    Examples:
        >>> f1_score(0.8, 0.6)
        0.6857142857142857
        >>> f1_score(0.0, 0.0)
        0.0
    """
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def mrr_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR) at k for retrieval evaluation.

    MRR measures the ranking quality by taking the reciprocal of the rank
    of the first relevant document found in the top-k results.

    Args:
        retrieved: List of retrieved document/chunk IDs in order of retrieval
        relevant: Set of relevant document/chunk IDs
        k: Number of top documents to consider

    Returns:
        float: MRR@k score between 0.0 and 1.0

    Formula:
        MRR@k = 1 / rank_of_first_relevant_document

    Examples:
        >>> mrr_at_k(["2.1", "1.1", "3.1"], {"1.1"}, 3)
        0.5  # First relevant at rank 2, so 1/2
        >>> mrr_at_k(["1.1", "2.1"], {"1.1"}, 2)
        1.0  # First relevant at rank 1, so 1/1
    """
    retrieved_at_k = retrieved[:k]
    for i, doc_id in enumerate(retrieved_at_k):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def map_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Calculate Mean Average Precision (MAP) at k for retrieval evaluation.

    MAP measures the overall ranking quality by averaging the precision
    scores at each position where a relevant document is found.

    Args:
        retrieved: List of retrieved document/chunk IDs in order of retrieval
        relevant: Set of relevant document/chunk IDs
        k: Number of top documents to consider

    Returns:
        float: MAP@k score between 0.0 and 1.0

    Formula:
        MAP@k = (1/|relevant|) * Σ(precision_at_rank_i for each relevant doc i)

    Examples:
        >>> map_at_k(["1.1", "2.1", "1.2"], {"1.1", "1.2"}, 3)
        0.75  # Precision at rank 1: 1.0, at rank 3: 0.5; avg: 0.75
    """
    if not relevant:
        return 0.0
    retrieved_at_k = retrieved[:k]
    precisions = []
    num_relevant_found = 0
    for i, doc_id in enumerate(retrieved_at_k):
        if doc_id in relevant:
            num_relevant_found += 1
            precisions.append(num_relevant_found / (i + 1))
    if not precisions:
        return 0.0
    return sum(precisions) / len(relevant)


def hit_rate_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Calculate Hit Rate@k for retrieval evaluation.

    Hit Rate@k is a binary metric that indicates whether at least one
    relevant document was found in the top-k results.

    Args:
        retrieved: List of retrieved document/chunk IDs in order of retrieval
        relevant: Set of relevant document/chunk IDs
        k: Number of top documents to consider

    Returns:
        float: Hit Rate@k score (0.0 or 1.0)

    Formula:
        Hit Rate@k = 1 if |relevant ∩ retrieved[:k]| > 0 else 0

    Examples:
        >>> hit_rate_at_k(["2.1", "3.1"], {"1.1"}, 2)
        0.0  # No relevant documents found
        >>> hit_rate_at_k(["1.1", "2.1"], {"1.1"}, 2)
        1.0  # At least one relevant document found
    """
    retrieved_at_k = retrieved[:k]
    return 1.0 if any(doc_id in relevant for doc_id in retrieved_at_k) else 0.0


def r_precision(retrieved: List[str], relevant: Set[str]) -> float:
    """
    Calculate R-Precision for retrieval evaluation.

    R-Precision is the precision at rank R, where R is the number of
    relevant documents for the query.

    Args:
        retrieved: List of retrieved document/chunk IDs in order of retrieval
        relevant: Set of relevant document/chunk IDs

    Returns:
        float: R-Precision score between 0.0 and 1.0

    Formula:
        R-Precision = Precision@R where R = |relevant|

    Examples:
        >>> r_precision(["1.1", "2.1", "1.2"], {"1.1", "1.2"})
        1.0  # 2 relevant docs, both found in top 2
        >>> r_precision(["2.1", "1.1", "3.1"], {"1.1", "1.2"})
        0.5  # 2 relevant docs, only 1 found in top 2
    """
    r = len(relevant)
    if r == 0:
        return 0.0
    return precision_at_k(retrieved, relevant, r)


def parse_chunk_label(label: str) -> tuple[int, int]:
    """
    Parse a chunk label string in format "X.Y" and return (document_id, page_number).

    Args:
        label: Chunk label string in format "X.Y" where X is document ID and Y is page number

    Returns:
        tuple[int, int]: (document_id, page_number)

    Examples:
        >>> parse_chunk_label("1.13")
        (1, 13)
        >>> parse_chunk_label("42.5")
        (42, 5)
    """
    try:
        doc_id_str, page_str = label.split(".")
        return (int(doc_id_str), int(page_str))
    except (ValueError, AttributeError):
        raise ValueError(f"Invalid chunk label format: {label}. Expected format: 'X.Y'")


def ndcg_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain (NDCG) at k.

    NDCG measures the ranking quality by considering both the relevance
    of documents and their positions in the ranked list, with a discount
    for lower-ranked positions.

    Args:
        retrieved: List of retrieved document/chunk IDs in order of retrieval
        relevant: Set of relevant document/chunk IDs
        k: Number of top documents to consider

    Returns:
        float: NDCG@k score between 0.0 and 1.0

    Formula:
        NDCG@k = DCG@k / IDCG@k
        DCG@k = Σ((2^relevance_i - 1) / log2(i + 2))
        IDCG@k = DCG of ideal ranking

    Examples:
        >>> ndcg_at_k(["1.1", "2.1", "1.2"], {"1.1", "1.2"}, 3)
        0.8154648767857288  # NDCG with relevance 1 for relevant docs
    """

    def dcg(rel: List[int]) -> float:
        """Calculate Discounted Cumulative Gain."""
        return sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(rel))

    retrieved_at_k = retrieved[:k]
    rel = [1 if doc_id in relevant else 0 for doc_id in retrieved_at_k]
    ideal_rel = [1] * min(len(relevant), k) + [0] * (k - min(len(relevant), k))
    dcg_val = dcg(rel)
    idcg_val = dcg(ideal_rel)
    if idcg_val == 0:
        return 1.0 if dcg_val == 0 else 0.0
    return dcg_val / idcg_val
