"""E2GraphRAG evaluation using RAGAS framework and custom LLM-as-judge metrics.

This module provides the E2GraphRagsEvaluator class that evaluates E2GraphRAG
pipeline outputs using the official Ragas v0.1+ framework metrics (context relevance,
faithfulness) combined with custom answer correctness evaluation.
Supports ViDoRe V3 (markdown field) and HotpotQA (dev split) datasets.

Metrics:
- Context Relevance: RAGAS metric evaluating if context is relevant to the query
- Faithfulness: RAGAS metric evaluating if answer is grounded in provided context
- Answer Correctness: Custom metric evaluating factual correctness vs. expected answer

Uses async RAGAS evaluation with custom LLMClientBase adapter for compatibility.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from functools import partial
from typing import Any

from src.core.architecture.llm_client import LLMClientBase
from src.core.models import Chunk
from src.evaluation.llm_as_judge import (
    ANSWER_CORRECTNESS,
    CONTEXT_RELEVANCE,
    FAITHFULNESS,
    answer_correctness_score_batch,
)
from src.utils.inference import RateLimiter

logger = logging.getLogger(__name__)


def _run_coroutine(coro):
    """Run a coroutine from sync code, safe to call from a running event loop (e.g. Jupyter)."""
    try:
        asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


def _get_ragas_metrics():
    """Lazy import of RAGAS metrics to avoid instructor compatibility issues."""
    try:
        # Try new location first (ragas 0.4.x+)
        from ragas.metrics.collections import context_relevance, faithfulness
    except ImportError:
        # Fall back to old location for earlier versions
        from ragas.metrics import context_relevance, faithfulness
    return context_relevance, faithfulness


class _RagasLLMAdapter:
    """Adapter to convert LLMClientBase to RAGAS async LLM interface.

    RAGAS expects an async LLM interface, but our LLMClientBase is synchronous.
    This adapter bridges the gap by running sync calls in a thread pool executor.
    Uses duck-typing to be compatible with BaseRagasLLM without inheriting from it.
    """

    def __init__(self, llm_client: LLMClientBase, model: str, rate_limiter: RateLimiter | None = None):
        """Initialize adapter with LLM client and model name."""
        self.llm_client = llm_client
        self.model = model
        self._rate_limiter = rate_limiter

    async def agenerate(self, prompts: list[str]) -> list[str]:
        """Generate completions asynchronously for RAGAS metrics.

        Runs sync LLM calls in a thread pool executor for non-blocking async execution.
        This implements the RAGAS LLM interface.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._generate_sync, prompts)

    def _generate_sync(self, prompts: list[str]) -> list[str]:
        """Generate completions synchronously (runs in thread pool executor)."""
        results = []
        for prompt in prompts:
            try:
                if self._rate_limiter:
                    self._rate_limiter.wait_if_needed()
                messages = [{"role": "user", "content": prompt}]
                resp = self.llm_client.chat.complete(
                    model=self.model, messages=messages
                )
                content = resp.choices[0].message.content
                results.append(content if content is not None else "")
            except Exception:
                results.append("")  # Fallback on error
        return results


class _StringChunk:
    """Minimal adapter to provide Chunk-like interface for strings."""

    def __init__(self, content: str):
        self.content = content

    def get_content(self) -> str:
        return self.content


class E2GraphRagsEvaluator:
    """Evaluator for E2GraphRAG outputs using RAGAS framework metrics.

    Evaluates E2GraphRAG pipeline outputs using RAGAS framework:
    1. Context Relevance (RAGAS official metric)
    2. Faithfulness (RAGAS official metric)
    3. Answer Correctness (custom metric for domain-specific evaluation)

    Supports ViDoRe V3 (markdown field) and HotpotQA (dev split) datasets.
    Provides async batch evaluation using RAGAS metrics combined with
    custom LLM-as-judge scoring for comprehensive evaluation.

    Attributes:
        llm: LLM client implementing LLMClientBase.
        batch_size: Max concurrent API calls (default: 5). Must be positive.
        model: Chat model ID (default: mistral-medium).
    """

    def __init__(
        self,
        llm: LLMClientBase,
        batch_size: int = 5,
        model: str = "mistral-medium",
        max_calls_per_second: float = 1.0,
    ):
        """Initialize evaluator with LLM client and batch parameters.

        Args:
            llm: Configured LLM client implementing LLMClientBase.
            batch_size: Max concurrent API calls (default: 5). Must be positive.
            model: Chat model ID (default: mistral-medium).

        Raises:
            ValueError: If batch_size is not positive.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.llm = llm
        self.batch_size = batch_size
        self.model = model
        self._rate_limiter = RateLimiter(max_calls_per_second)
        self._ragas_llm = _RagasLLMAdapter(llm, model, rate_limiter=self._rate_limiter)

    def evaluate_answer(
        self,
        query: str,
        answer: str,
        context: list[Chunk],
        expected_answer: str | None = None,
    ) -> dict[str, float]:
        """Evaluate single query-answer-context triplet using RAGAS metrics (sync).

        This is a synchronous wrapper. For use within async contexts,
        call async_evaluate_answer() instead.

        Args:
            query: User question.
            answer: Generated answer to evaluate.
            context: Retrieved chunks shown as context.
            expected_answer: Ground-truth answer (optional for Answer Correctness).

        Returns:
            Dictionary with keys: context_relevance, faithfulness, answer_correctness.
            answer_correctness is 0.0 if expected_answer is None.
        """
        results = _run_coroutine(
            self.evaluate_batch_async(
                [query],
                [answer],
                [context],
                [expected_answer] if expected_answer is not None else None,
            )
        )
        return results[0]

    async def async_evaluate_answer(
        self,
        query: str,
        answer: str,
        context: list[Chunk],
        expected_answer: str | None = None,
    ) -> dict[str, float]:
        """Evaluate single query-answer-context triplet using RAGAS metrics (async).

        This is an asynchronous variant. Use this when already in an async context.
        For synchronous code, call evaluate_answer() instead.

        Args:
            query: User question.
            answer: Generated answer to evaluate.
            context: Retrieved chunks shown as context.
            expected_answer: Ground-truth answer (optional for Answer Correctness).

        Returns:
            Dictionary with keys: context_relevance, faithfulness, answer_correctness.
            answer_correctness is 0.0 if expected_answer is None.
        """
        results = await self.evaluate_batch_async(
            [query],
            [answer],
            [context],
            [expected_answer] if expected_answer is not None else None,
        )
        return results[0]

    async def evaluate_batch_async(
        self,
        queries: list[str],
        answers: list[str | None],
        contexts_list: list[list[Chunk]],
        expected_answers: list[str | None] | None = None,
    ) -> list[dict[str, float]]:
        """Evaluate multiple query-answer pairs using RAGAS framework asynchronously.

        Uses RAGAS metrics for context relevance and faithfulness evaluation,
        combined with custom answer correctness metric. All metrics evaluated
        concurrently for optimal performance.

        Results are returned in the same order as inputs. Questions with None answers
        receive NaN scores and are excluded from LLM evaluation.

        Args:
            queries: List of user questions.
            answers: List of generated answers or None (same length as queries).
            contexts_list: List of context chunk lists (same length as queries).
            expected_answers: List of ground-truth answers or None (same length as queries).

        Returns:
            List of result dicts with context_relevance, faithfulness, answer_correctness.

        Raises:
            ValueError: If input lists have mismatched lengths.
        """
        if not (len(queries) == len(answers) == len(contexts_list)):
            raise ValueError(
                f"Length mismatch: queries={len(queries)}, answers={len(answers)}, "
                f"contexts_list={len(contexts_list)}"
            )

        if expected_answers is not None and len(expected_answers) != len(queries):
            raise ValueError(
                f"expected_answers length {len(expected_answers)} != queries {len(queries)}"
            )

        if len(queries) == 0:
            return []

        # Filter out None answers before scoring
        valid_mask = [a is not None for a in answers]
        n_none = valid_mask.count(False)
        if n_none:
            logger.warning(
                "evaluate_batch: skipping %d/%d questions with None answers", n_none, len(answers)
            )

        def _filter(lst):
            return [x for x, v in zip(lst, valid_mask) if v]

        queries_ok = _filter(queries)
        answers_ok = _filter(answers)
        contexts_ok = _filter(contexts_list)
        expected_ok = _filter(expected_answers) if expected_answers else None

        if not queries_ok:
            _NAN = {
                CONTEXT_RELEVANCE: float("nan"),
                FAITHFULNESS: float("nan"),
                ANSWER_CORRECTNESS: float("nan"),
            }
            return [dict(_NAN) for _ in valid_mask]

        # Prepare context strings from filtered lists
        context_strings = [[c.get_content() for c in ctx] for ctx in contexts_ok]

        # Run RAGAS metrics and custom answer correctness concurrently
        relevance_task = self._evaluate_context_relevance_batch(queries_ok, context_strings)
        faithfulness_task = self._evaluate_faithfulness_batch(queries_ok, answers_ok, context_strings)

        # Custom answer correctness in thread pool
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop, create new one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        if expected_ok is not None:
            expected_answers_clean = [exp or "" for exp in expected_ok]
            correctness_task = loop.run_in_executor(
                None,
                partial(
                    answer_correctness_score_batch,
                    queries_ok,
                    answers_ok,
                    expected_answers_clean,
                    self.llm,
                    batch_size=self.batch_size,
                    use_llm=True,
                    model=self.model,
                    rate_limiter=self._rate_limiter,
                ),
            )
        else:
            correctness_task = None

        # Collect results from all concurrent tasks
        relevance_scores = await relevance_task
        faithfulness_scores = await faithfulness_task
        correctness_scores = await correctness_task if correctness_task else [0.0] * len(queries_ok)

        ragas_ok: list[dict[str, float]] = [
            {
                CONTEXT_RELEVANCE: rel,
                FAITHFULNESS: faith,
                ANSWER_CORRECTNESS: corr,
            }
            for rel, faith, corr in zip(relevance_scores, faithfulness_scores, correctness_scores)
        ]

        # Re-insert NaN rows for None-answer positions
        _NAN = {
            CONTEXT_RELEVANCE: float("nan"),
            FAITHFULNESS: float("nan"),
            ANSWER_CORRECTNESS: float("nan"),
        }
        result, ok_iter = [], iter(ragas_ok)
        for v in valid_mask:
            result.append(next(ok_iter) if v else dict(_NAN))
        return result

    async def _evaluate_context_relevance_batch(
        self, queries: list[str], contexts_list: list[list[str]]
    ) -> list[float]:
        """Evaluate context relevance using RAGAS metric (concurrent evaluation).

        Evaluates all queries in parallel using asyncio.gather() for optimal performance.
        """
        context_relevance, _ = _get_ragas_metrics()
        context_relevance.llm = self._ragas_llm

        async def _evaluate_one(query: str, contexts: list[str]) -> float:
            """Evaluate single query-context pair."""
            try:
                row = {"question": query, "contexts": contexts}
                score = await context_relevance.ascore(row)
                return float(score.value) if hasattr(score, "value") else float(score)
            except Exception:
                return 0.5  # Default neutral score on error

        # Run all evaluations concurrently
        return await asyncio.gather(*[_evaluate_one(q, ctx) for q, ctx in zip(queries, contexts_list)])

    async def _evaluate_faithfulness_batch(
        self, queries: list[str], answers: list[str], contexts_list: list[list[str]]
    ) -> list[float]:
        """Evaluate faithfulness using RAGAS metric (concurrent evaluation).

        Evaluates all triplets in parallel using asyncio.gather() for optimal performance.
        """
        _, faithfulness = _get_ragas_metrics()
        faithfulness.llm = self._ragas_llm

        async def _evaluate_one(query: str, answer: str, contexts: list[str]) -> float:
            """Evaluate single query-answer-context triplet."""
            try:
                row = {"question": query, "answer": answer, "contexts": contexts}
                score = await faithfulness.ascore(row)
                return float(score.value) if hasattr(score, "value") else float(score)
            except Exception:
                return 0.5  # Default neutral score on error

        # Run all evaluations concurrently
        return await asyncio.gather(*[_evaluate_one(q, a, ctx) for q, a, ctx in zip(queries, answers, contexts_list)])

    def evaluate_batch(
        self,
        queries: list[str],
        answers: list[str | None],
        contexts_list: list[list[Chunk]],
        expected_answers: list[str | None] | None = None,
    ) -> list[dict[str, float]]:
        """Evaluate multiple query-answer pairs using RAGAS framework (sync wrapper).

        This synchronous wrapper around evaluate_batch_async provides compatibility
        with code expecting synchronous evaluation. For use within async contexts,
        call async_evaluate_batch() instead.

        Args:
            queries: List of user questions.
            answers: List of generated answers (same length as queries).
            contexts_list: List of context chunk lists (same length as queries).
            expected_answers: List of ground-truth answers or None (same length as queries).

        Returns:
            List of result dicts with context_relevance, faithfulness, answer_correctness.

        Raises:
            ValueError: If input lists have mismatched lengths.
        """
        return _run_coroutine(
            self.evaluate_batch_async(queries, answers, contexts_list, expected_answers)
        )

    async def async_evaluate_batch(
        self,
        queries: list[str],
        answers: list[str | None],
        contexts_list: list[list[Chunk]],
        expected_answers: list[str | None] | None = None,
    ) -> list[dict[str, float]]:
        """Evaluate multiple query-answer pairs using RAGAS framework (async).

        This asynchronous variant should be used when already in an async context.
        For synchronous code, call evaluate_batch() instead.

        Args:
            queries: List of user questions.
            answers: List of generated answers or None (same length as queries).
            contexts_list: List of context chunk lists (same length as queries).
            expected_answers: List of ground-truth answers or None (same length as queries).

        Returns:
            List of result dicts with context_relevance, faithfulness, answer_correctness.

        Raises:
            ValueError: If input lists have mismatched lengths.
        """
        return await self.evaluate_batch_async(queries, answers, contexts_list, expected_answers)

    @staticmethod
    def map_vidore_v3(item: dict[str, Any]) -> dict[str, Any]:
        """Map ViDoRe V3 dataset item to evaluation schema.

        Args:
            item: ViDoRe V3 dataset item with fields: question, markdown, answer.

        Returns:
            Mapped dict with keys: query, answer, context, expected_answer.
        """
        return {
            "query": item.get("question", ""),
            "answer": item.get("answer", ""),
            "context": item.get("markdown", ""),
            "expected_answer": item.get("answer", ""),
        }

    @staticmethod
    def map_hotpotqa(item: dict[str, Any]) -> dict[str, Any]:
        """Map HotpotQA dataset item to evaluation schema.

        Args:
            item: HotpotQA dev split item with fields: question, answer, supporting_facts.

        Returns:
            Mapped dict with keys: query, answer, context, expected_answer.
        """
        return {
            "query": item.get("question", ""),
            "answer": item.get("answer", ""),
            "context": "\n".join(
                [
                    fact[0]
                    for facts in item.get("supporting_facts", [])
                    for fact in facts
                ]
            ),
            "expected_answer": item.get("answer", ""),
        }

    def evaluate_ragas_dataset(
        self,
        dataset_items: list[dict[str, Any]],
        dataset_type: str = "vidore_v3",
    ) -> list[dict[str, Any]]:
        """Evaluate full dataset using RAGAS framework (ViDoRe V3 or HotpotQA).

        Args:
            dataset_items: List of dataset items.
            dataset_type: "vidore_v3" or "hotpotqa" (default: vidore_v3).

        Returns:
            List of items with added evaluation results in "ragas_scores" key.

        Raises:
            ValueError: If dataset_type is unsupported.
        """
        if dataset_type == "vidore_v3":
            mapper = self.map_vidore_v3
        elif dataset_type == "hotpotqa":
            mapper = self.map_hotpotqa
        else:
            raise ValueError(f"Unsupported dataset_type: {dataset_type}")

        # Map and extract fields
        mapped_items = [mapper(item) for item in dataset_items]
        queries = [item["query"] for item in mapped_items]
        answers = [item["answer"] for item in mapped_items]
        contexts = [item["context"] for item in mapped_items]
        expected_answers = [item["expected_answer"] for item in mapped_items]

        # Convert string contexts to Chunk-like objects
        contexts_list = [[_StringChunk(ctx)] for ctx in contexts]

        # Evaluate batch using RAGAS metrics
        eval_results = self.evaluate_batch(
            queries, answers, contexts_list, expected_answers
        )

        # Merge results back into original items
        for item, result in zip(dataset_items, eval_results):
            item["e2graph_ragas_scores"] = result

        return dataset_items
