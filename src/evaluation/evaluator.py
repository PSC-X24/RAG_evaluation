"""
retrieval_metrics/evaluator.py
Evaluator for retrieval metrics on RagDatasetAnswers.
"""

from typing import List, Union
from src.classes import (
    RagDatasetAnswers,
    RagDatasetAnswer,
    RagDatasetResults,
    RagAnswer,
    Scores,
)
from .metrics import (
    precision_at_k,
    recall_at_k,
    f1_score,
    mrr_at_k,
    map_at_k,
    hit_rate_at_k,
    r_precision,
    ndcg_at_k,
)


class RetrievalMetricsEvaluator:
    """
    Evaluator for retrieval metrics on RAG system outputs.

    This class provides a unified interface for evaluating retrieval performance
    across different data structures (single answers, datasets, or multiple datasets).
    Metrics are calculated in-place and stored on the input objects.

    Attributes:
        enabled_metrics (List[str]): List of metric names to calculate
        config (Dict[str, Any]): Configuration dictionary for metrics

    Example:
        >>> evaluator = RetrievalMetricsEvaluator()
        >>> evaluator.evaluate(rag_answer)  # Updates rag_answer.scores
        >>> evaluator.evaluate(dataset_answers)  # Updates all answer scores
        >>> evaluator.evaluate(results)  # Updates all scores across datasets
    """

    def __init__(self, metrics: List[str] = None):
        self.metrics = metrics or [
            "precision",
            "recall",
            "f1",
            "ndcg",
            "mrr",
            "map",
            "hit_rate",
            "r_precision",
        ]

    def evaluate(
        self,
        obj: Union[RagAnswer, RagDatasetAnswers, RagDatasetAnswer, RagDatasetResults],
    ) -> None:
        """
        Evaluate retrieval metrics and update scores in-place.
        Args:
            obj: RagAnswer, RagDatasetAnswers, RagDatasetAnswer or RagDatasetResults
        Returns:
            None (scores updated in-place)
        """
        if isinstance(obj, RagDatasetResults):
            self._evaluate_dataset_results(obj)
        elif isinstance(obj, RagDatasetAnswers):
            self._evaluate_dataset_answers(obj)
        elif isinstance(obj, (RagDatasetAnswer, RagAnswer)):
            self._evaluate_single_answer(obj)
        else:
            raise TypeError(f"Unsupported type for evaluation: {type(obj)}")

    def _evaluate_dataset_results(self, results: RagDatasetResults) -> None:
        """Evaluate metrics for results across multiple datasets and update scores in-place."""
        for dataset_name, dataset_answers in results.datasets.items():
            self._evaluate_dataset_answers(dataset_answers)

    def _evaluate_dataset_answers(self, answers: RagDatasetAnswers) -> None:
        """Evaluate metrics for a dataset of answers and update scores in-place."""
        for qid, ans in answers.answers.items():
            # Evaluate and update scores for this answer
            scores = self._evaluate_single_answer(ans)
            ans.scores = scores

    def _evaluate_single_answer(self, ans: Union[RagDatasetAnswer, RagAnswer]) -> Scores:
        """Evaluate metrics for a single answer and update scores in-place."""
        # Handle missing or empty retrieved_chunks and relevant_chunks
        retrieved = getattr(ans, "retrieved_chunks", []) or []
        relevant = set(getattr(ans, "relevant_chunks", []) or [])

        # Use the answer's k value (number of chunks that were supposed to be retrieved)
        k = getattr(ans, "k", None)  # Get k from answer if present
        if k is None:
            k = len(retrieved)  # Default to actual retrieved chunks if k not present

        # Calculate all metrics using the answer's k value
        precision = precision_at_k(retrieved, relevant, k)
        recall = recall_at_k(retrieved, relevant, k)
        f1 = f1_score(precision, recall)
        ndcg = ndcg_at_k(retrieved, relevant, k)
        mrr = mrr_at_k(retrieved, relevant, k)
        map_score = map_at_k(retrieved, relevant, k)
        hit_rate = hit_rate_at_k(retrieved, relevant, k)
        r_prec = r_precision(retrieved, relevant)

        scores = Scores(
            precision=precision,
            recall=recall,
            f1=f1,
            ndcg=ndcg,
            mrr=mrr,
            map=map_score,
            hit_rate=hit_rate,
            r_precision=r_prec,
        )

        # Update scores in-place
        ans.scores = scores

        return scores


def evaluate_metrics_for_dataset(dataset_answers: RagDatasetAnswers) -> None:
    """
    Evaluate metrics for a dataset and optionally display results.

    This function evaluates metrics in-place on the dataset_answers object.
    The scores are stored directly on each RagDatasetAnswer object.
    Each answer's k value (number of chunks that were supposed to be retrieved) is used for metrics calculation.
    Saving is controlled by the matrix runner, not this function.
    """
    from src.utils.config import get_config

    config = get_config()
    metrics_cfg = config.get("metrics", {}).get("retrieval", {})
    enabled_metrics = metrics_cfg.get(
        "enabled_metrics",
        ["precision", "recall", "f1", "ndcg", "mrr", "map", "hit_rate", "r_precision"],
    )
    print_results = metrics_cfg.get("print_to_terminal", True)  # Use 'print_to_terminal' to match config

    evaluator = RetrievalMetricsEvaluator(metrics=enabled_metrics)
    evaluator.evaluate(dataset_answers)

    if print_results:
        # Convert to old format for display compatibility
        summary = {m: 0.0 for m in enabled_metrics}
        n = len(dataset_answers.answers)

        for ans in dataset_answers.answers.values():
            if ans.scores:
                for m in enabled_metrics:
                    summary[m] += getattr(ans.scores, m, 0.0) or 0.0

        # Average summary
        for m in summary:
            summary[m] = summary[m] / n if n > 0 else 0.0

        display_data = {
            "summary": summary,
            "per_question": {
                qid: {
                    "precision": ans.scores.precision if ans.scores else 0.0,
                    "recall": ans.scores.recall if ans.scores else 0.0,
                    "f1": ans.scores.f1 if ans.scores else 0.0,
                    "ndcg": ans.scores.ndcg if ans.scores else 0.0,
                    "mrr": ans.scores.mrr if ans.scores else 0.0,
                    "map": ans.scores.map if ans.scores else 0.0,
                    "hit_rate": ans.scores.hit_rate if ans.scores else 0.0,
                    "r_precision": ans.scores.r_precision if ans.scores else 0.0,
                }
                for qid, ans in dataset_answers.answers.items()
            },
        }
        # Print metrics summary to terminal
        print("Summary of Retrieval Metrics:")
        for metric_name, value in summary.items():
            # Show integers as integers, floats with 3 decimal places
            if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
                print(f"{metric_name}: {int(value)}")
            else:
                print(f"{metric_name}: {value:.3f}")
