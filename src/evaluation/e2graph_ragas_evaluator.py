"""E2GraphRAG evaluation using custom LLM-as-judge metrics.

Evaluates RAG pipeline outputs using three LLM-based metrics:
- Context Relevance: binary judge (0/1) — does context address the query?
- Faithfulness: Likert 1-5 normalized to [0, 1] — is the answer grounded in context?
- Answer Correctness: binary judge (0/1) — does the answer match the expected answer?

All three metrics use the same LLM client via batch_executor for rate-limited
parallel execution. RAGAS is NOT used (its 0.4.x API is incompatible with our
LLM client interface; custom implementations are equivalent and more reliable).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from functools import partial
from typing import Any

from src.core.architecture.llm_client import LLMClientBase
from src.core.models import Chunk
from src.evaluation.llm_as_judge import (
    ANSWER_CORRECTNESS,
    CONTEXT_RELEVANCE,
    FAITHFULNESS,
    answer_correctness_score_batch,
    context_relevance_score_batch,
    faithfulness_score_batch,
)


def _run_async(coro):
    """Run a coroutine from sync code, compatible with Jupyter's running event loop."""
    try:
        asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


class _StringChunk:
    """Minimal adapter to provide Chunk-like interface for strings."""

    def __init__(self, content: str):
        self.content = content

    def get_content(self) -> str:
        return self.content


class E2GraphRagsEvaluator:
    """Evaluator for RAG outputs using custom LLM-as-judge metrics.

    Evaluates RAG pipeline outputs using three LLM-based metrics:
    1. Context Relevance (binary 0/1)
    2. Faithfulness (Likert 1-5 normalized to [0, 1])
    3. Answer Correctness (binary 0/1)

    All metrics use the same LLM client via BatchExecutor for rate-limited
    parallel API calls.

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
    ):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.llm = llm
        self.batch_size = batch_size
        self.model = model

    def evaluate_answer(
        self,
        query: str,
        answer: str,
        context: list[Chunk],
        expected_answer: str | None = None,
    ) -> dict[str, float]:
        """Evaluate single query-answer-context triplet (sync).

        Args:
            query: User question.
            answer: Generated answer to evaluate.
            context: Retrieved chunks shown as context.
            expected_answer: Ground-truth answer (optional).

        Returns:
            Dictionary with keys: context_relevance, faithfulness, answer_correctness.
        """
        results = _run_async(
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
        """Evaluate single query-answer-context triplet (async)."""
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
        answers: list[str],
        contexts_list: list[list[Chunk]],
        expected_answers: list[str | None] | None = None,
    ) -> list[dict[str, float]]:
        """Evaluate multiple query-answer pairs asynchronously.

        Runs context_relevance, faithfulness, and answer_correctness concurrently
        using loop.run_in_executor so each batch function runs in a thread pool.

        Args:
            queries: List of user questions.
            answers: List of generated answers (same length as queries).
            contexts_list: List of context chunk lists (same length as queries).
            expected_answers: List of ground-truth answers or None.

        Returns:
            List of result dicts with context_relevance, faithfulness, answer_correctness.
        """
        if not (len(queries) == len(answers) == len(contexts_list)):
            raise ValueError(
                f"Length mismatch: queries={len(queries)}, answers={len(answers)}, contexts_list={len(contexts_list)}"
            )
        if expected_answers is not None and len(expected_answers) != len(queries):
            raise ValueError(f"expected_answers length {len(expected_answers)} != queries {len(queries)}")
        if len(queries) == 0:
            return []

        # Convert Chunk objects to _StringChunk wrappers (context_relevance_score / faithfulness_score
        # call get_content() on each chunk, which _StringChunk implements).
        chunk_lists: list[list[_StringChunk]] = [
            [_StringChunk(c.get_content()) for c in ctx] for ctx in contexts_list
        ]

        loop = asyncio.get_running_loop()

        relevance_task = loop.run_in_executor(
            None,
            partial(
                context_relevance_score_batch,
                queries,
                chunk_lists,
                self.llm,
                batch_size=self.batch_size,
                model=self.model,
            ),
        )
        faithfulness_task = loop.run_in_executor(
            None,
            partial(
                faithfulness_score_batch,
                queries,
                answers,
                chunk_lists,
                self.llm,
                batch_size=self.batch_size,
                model=self.model,
            ),
        )

        if expected_answers is not None:
            expected_answers_clean = [exp or "" for exp in expected_answers]
            correctness_task = loop.run_in_executor(
                None,
                partial(
                    answer_correctness_score_batch,
                    queries,
                    answers,
                    expected_answers_clean,
                    self.llm,
                    batch_size=self.batch_size,
                    use_llm=True,
                    model=self.model,
                ),
            )
        else:
            correctness_task = None

        relevance_scores = await relevance_task
        faithfulness_scores = await faithfulness_task
        correctness_scores = await correctness_task if correctness_task else [0.0] * len(queries)

        return [
            {
                CONTEXT_RELEVANCE: rel,
                FAITHFULNESS: faith,
                ANSWER_CORRECTNESS: corr,
            }
            for rel, faith, corr in zip(relevance_scores, faithfulness_scores, correctness_scores)
        ]

    def evaluate_batch(
        self,
        queries: list[str],
        answers: list[str],
        contexts_list: list[list[Chunk]],
        expected_answers: list[str | None] | None = None,
    ) -> list[dict[str, float]]:
        """Evaluate multiple query-answer pairs (sync wrapper).

        Args:
            queries: List of user questions.
            answers: List of generated answers (same length as queries).
            contexts_list: List of context chunk lists (same length as queries).
            expected_answers: List of ground-truth answers or None.

        Returns:
            List of result dicts with context_relevance, faithfulness, answer_correctness.
        """
        return _run_async(self.evaluate_batch_async(queries, answers, contexts_list, expected_answers))

    async def async_evaluate_batch(
        self,
        queries: list[str],
        answers: list[str],
        contexts_list: list[list[Chunk]],
        expected_answers: list[str | None] | None = None,
    ) -> list[dict[str, float]]:
        """Evaluate multiple query-answer pairs (async variant)."""
        return await self.evaluate_batch_async(queries, answers, contexts_list, expected_answers)

    @staticmethod
    def map_vidore_v3(item: dict[str, Any]) -> dict[str, Any]:
        """Map ViDoRe V3 dataset item to evaluation schema."""
        return {
            "query": item.get("question", ""),
            "answer": item.get("answer", ""),
            "context": item.get("markdown", ""),
            "expected_answer": item.get("answer", ""),
        }

    @staticmethod
    def map_hotpotqa(item: dict[str, Any]) -> dict[str, Any]:
        """Map HotpotQA dataset item to evaluation schema."""
        return {
            "query": item.get("question", ""),
            "answer": item.get("answer", ""),
            "context": "\n".join([fact[0] for facts in item.get("supporting_facts", []) for fact in facts]),
            "expected_answer": item.get("answer", ""),
        }

    def evaluate_ragas_dataset(
        self,
        dataset_items: list[dict[str, Any]],
        dataset_type: str = "vidore_v3",
    ) -> list[dict[str, Any]]:
        """Evaluate full dataset (ViDoRe V3 or HotpotQA).

        Args:
            dataset_items: List of dataset items.
            dataset_type: "vidore_v3" or "hotpotqa".

        Returns:
            List of items with added evaluation results in "e2graph_ragas_scores" key.
        """
        if dataset_type == "vidore_v3":
            mapper = self.map_vidore_v3
        elif dataset_type == "hotpotqa":
            mapper = self.map_hotpotqa
        else:
            raise ValueError(f"Unsupported dataset_type: {dataset_type}")

        mapped_items = [mapper(item) for item in dataset_items]
        queries = [item["query"] for item in mapped_items]
        answers = [item["answer"] for item in mapped_items]
        contexts_list = [[_StringChunk(item["context"])] for item in mapped_items]
        expected_answers = [item["expected_answer"] for item in mapped_items]

        eval_results = self.evaluate_batch(queries, answers, contexts_list, expected_answers)

        for item, result in zip(dataset_items, eval_results):
            item["e2graph_ragas_scores"] = result

        return dataset_items
