"""Query taxonomy evaluator for E2GraphRAG on ViDoRe V3 query types.

This module provides targeted evaluation of E2GraphRAG performance across
all 5 ViDoRe V3 query types with component-level tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from src.core.architecture.llm_client import LLMClientBase
from src.evaluation.e2graph_ragas_evaluator import E2GraphRagsEvaluator


def _safe_mean(values: list[float]) -> float:
    """Safely compute mean of values list, returning 0.0 for empty list."""
    return sum(values) / len(values) if values else 0.0


@dataclass
class QueryTypePerformance:
    """Performance metrics for a single query type."""

    query_type: str
    total_queries: int = 0
    avg_context_relevance: float = 0.0
    avg_faithfulness: float = 0.0
    avg_answer_correctness: float = 0.0
    component_used: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


class QueryTaxonomyEvaluator:
    """Evaluate E2GraphRAG across all ViDoRe V3 query types.

    Categorizes queries and evaluates performance per-type, with component
    attribution (entity-to-chunk index, hierarchical summary tree, graph traversal).

    Attributes:
        evaluator: E2GraphRagsEvaluator instance.
    """

    VIDORE_QUERY_TYPES = {
        "extractive": {
            "target_component": "Entity-to-chunk index lookup and local graph traversal",
            "expected_advantage": "Direct entity matching enables near-zero-hop retrieval with high precision",
            "detector": lambda q: any(
                keyword in q.lower()
                for keyword in ["who is", "what is", "where is", "when", "which", "list the"]
            ) and not any(kw in q.lower() for kw in ["compare", "vs", "versus", "difference", "given", "and"]),
        },
        "open_ended": {
            "target_component": "Hierarchical summary tree aggregation",
            "expected_advantage": "Summary tree abstractions provide coarse-to-fine ranking for diverse answer formats",
            "detector": lambda q: any(
                keyword in q.lower()
                for keyword in ["discuss", "explain", "describe", "summarize", "what are the"]
            ) and not any(kw in q.lower() for kw in ["compare", "vs", "versus", "given that"]),
        },
        "compare_contrast": {
            "target_component": "Bidirectional entity-to-chunk edges",
            "expected_advantage": "Graph enables joint retrieval of entity pairs; contrast emerges from shared chunks",
            "detector": lambda q: any(
                keyword in q.lower() for keyword in ["compare", " vs ", "versus", "difference between", "similar", "both"]
            ),
        },
        "multi_hop": {
            "target_component": "Graph traversal with adaptive gleaning",
            "expected_advantage": "Explicit entity connections support reasoning chains; gleaning expands search progressively",
            "detector": lambda q: any(
                phrase in q.lower() for phrase in ["given that", "given the", " if ", " then ", "involves", "through", "via"]
            ),
        },
        "numerical": {
            "target_component": "Entity graph filtered by value attributes",
            "expected_advantage": "Graph structure enables value-based filtering; reduces noise before search",
            "detector": lambda q: any(
                keyword in q.lower()
                for keyword in ["how many", "how much", "count", "total", "number of"]
            ) or any(char.isdigit() for char in q),
        },
    }

    def __init__(self, evaluator: E2GraphRagsEvaluator):
        """Initialize taxonomy evaluator.

        Args:
            evaluator: E2GraphRagsEvaluator instance.
        """
        self.evaluator = evaluator
        self.type_performances: dict[str, QueryTypePerformance] = {}

    def classify_query(self, query: str) -> str:
        """Classify query into ViDoRe V3 type using priority ordering.

        Args:
            query: Query text.

        Returns:
            Query type name (extractive, open_ended, compare_contrast, multi_hop, numerical).
        """
        # Priority order: high-specificity types first
        priority_order = ["numerical", "multi_hop", "compare_contrast", "extractive", "open_ended"]
        
        for qtype in priority_order:
            if self.VIDORE_QUERY_TYPES[qtype]["detector"](query):
                return qtype

        # Fallback to open_ended if no match
        return "open_ended"

    def evaluate_by_type(
        self,
        dataset_items: list[dict[str, Any]],
        compute_component_metrics: Optional[Callable[[str], dict[str, Any]]] = None,
    ) -> dict[str, QueryTypePerformance]:
        """Evaluate dataset partitioned by query type.

        Args:
            dataset_items: List of dataset items with "question" field.
            compute_component_metrics: Optional function to compute component-level
                metrics given a query type.

        Returns:
            Dict mapping query type to QueryTypePerformance.
        """
        # Partition by query type
        partitions: dict[str, list[dict[str, Any]]] = {qtype: [] for qtype in self.VIDORE_QUERY_TYPES}
        for item in dataset_items:
            query = item.get("question", "")
            qtype = self.classify_query(query)
            partitions[qtype].append(item)

        # Evaluate each partition
        for qtype, items in partitions.items():
            if not items:
                continue

            # Use ViDoRe V3 mapper
            eval_results = self.evaluator.evaluate_ragas_dataset(
                items, dataset_type="vidore_v3"
            )

            # Aggregate scores
            perf = QueryTypePerformance(
                query_type=qtype,
                total_queries=len(items),
                component_used=self.VIDORE_QUERY_TYPES[qtype]["target_component"],
            )

            relevance_scores = []
            faithfulness_scores = []
            correctness_scores = []

            for result in eval_results:
                scores = result.get("e2graph_ragas_scores", {})
                relevance_scores.append(scores.get("context_relevance", 0.0))
                faithfulness_scores.append(scores.get("faithfulness", 0.0))
                correctness_scores.append(scores.get("answer_correctness", 0.0))

            perf.avg_context_relevance = _safe_mean(relevance_scores)
            perf.avg_faithfulness = _safe_mean(faithfulness_scores)
            perf.avg_answer_correctness = _safe_mean(correctness_scores)

            # Compute component-level metrics if provided
            if compute_component_metrics:
                perf.metrics = compute_component_metrics(qtype)

            self.type_performances[qtype] = perf

        return self.type_performances

    def print_summary(self) -> None:
        """Print evaluation summary by query type."""
        print("\n" + "=" * 80)
        print("E2GraphRAG Evaluation by ViDoRe V3 Query Type")
        print("=" * 80)

        for qtype in self.VIDORE_QUERY_TYPES:
            if qtype not in self.type_performances:
                continue

            perf = self.type_performances[qtype]
            print(f"\n{qtype.upper()} ({perf.total_queries} queries)")
            print(f"  Component: {perf.component_used}")
            print(f"  Expected advantage: {self.VIDORE_QUERY_TYPES[qtype]['expected_advantage']}")
            print(f"  Context Relevance: {perf.avg_context_relevance:.3f}")
            print(f"  Faithfulness: {perf.avg_faithfulness:.3f}")
            print(f"  Answer Correctness: {perf.avg_answer_correctness:.3f}")
            if perf.metrics:
                for metric_name, value in perf.metrics.items():
                    print(f"  {metric_name}: {value}")

        print("\n" + "=" * 80)
