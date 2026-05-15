"""E2GraphRAG evaluation using custom LLM-as-judge metrics.

Metrics:
- Context Relevance: yes/no LLM judge — is the context relevant to the query?
- Faithfulness: Likert 1–5 LLM judge — is the answer grounded in the context? (normalized 0–1)
- Answer Correctness: yes/no metric evaluating factual correctness vs. expected answer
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
from src.evaluation.llm_parsing_utils import build_messages, parse_yes_no
from src.utils.inference import RateLimiter

logger = logging.getLogger(__name__)

_RELEVANCE_SYSTEM = (
    "Given the question and context passages below, answer YES if the context is "
    "relevant to the question, or NO if it is not."
)
_FAITHFULNESS_SYSTEM = (
    "Given the question, answer, and context passages below, rate how faithfully "
    "the answer is grounded in the provided context on a scale from 1 (not grounded) "
    "to 5 (fully grounded). End your response with the rating digit."
)


def _run_coroutine(coro):
    """Run a coroutine from sync code, safe to call from a running event loop (e.g. Jupyter)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _parse_likert_score(text: str) -> float:
    """Parse the last Likert 1–5 digit from text. Returns (d-1)/4 or 0.0 if not found."""
    digits = [int(c) for c in text if c in "12345"]
    if not digits:
        return float("nan")
    return (digits[-1] - 1) / 4


class _StringChunk:
    """Minimal adapter to provide Chunk-like interface for strings."""

    def __init__(self, content: str):
        self.content = content

    def get_content(self) -> str:
        return self.content


class E2GraphRagsEvaluator:
    """Evaluator for E2GraphRAG outputs using custom LLM-as-judge metrics.

    Evaluates pipeline outputs using direct LLM-as-judge calls:
    1. Context Relevance: yes/no judge — is context relevant to the query?
    2. Faithfulness: Likert 1–5 judge — is answer grounded in context? (normalized to 0–1)
    3. Answer Correctness: yes/no judge — is answer factually correct vs. expected?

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
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if max_calls_per_second <= 0:
            raise ValueError(f"max_calls_per_second must be positive, got {max_calls_per_second}")
        self.llm = llm
        self.batch_size = batch_size
        self.model = model
        self._relevance_limiter = RateLimiter(max_calls_per_second)
        self._faithfulness_limiter = RateLimiter(max_calls_per_second)
        self._correctness_limiter = RateLimiter(max_calls_per_second)

    def evaluate_answer(
        self,
        query: str,
        answer: str,
        context: list[Chunk],
        expected_answer: str | None = None,
    ) -> dict[str, float]:
        """Evaluate single query-answer-context triplet (sync wrapper)."""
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
        answers: list[str | None],
        contexts_list: list[list[Chunk]],
        expected_answers: list[str | None] | None = None,
    ) -> list[dict[str, float]]:
        """Evaluate multiple query-answer pairs using LLM-as-judge metrics asynchronously."""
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

        context_strings = [[c.get_content() for c in ctx] for ctx in contexts_ok]

        # Run evaluations sequentially — all three share the same Azure endpoint and
        # concurrent metric calls combine to exceed the per-endpoint rate limit.
        relevance_scores = await self._evaluate_context_relevance_batch(queries_ok, context_strings)
        faithfulness_scores = await self._evaluate_faithfulness_batch(queries_ok, answers_ok, context_strings)

        if expected_ok is not None:
            expected_answers_clean = [exp or "" for exp in expected_ok]
            loop = asyncio.get_running_loop()
            correctness_scores = await loop.run_in_executor(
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
                    rate_limiter=self._correctness_limiter,
                ),
            )
        else:
            correctness_scores = [0.0] * len(queries_ok)

        ragas_ok: list[dict[str, float]] = [
            {
                CONTEXT_RELEVANCE: rel,
                FAITHFULNESS: faith,
                ANSWER_CORRECTNESS: corr,
            }
            for rel, faith, corr in zip(relevance_scores, faithfulness_scores, correctness_scores)
        ]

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
        loop = asyncio.get_running_loop()
        semaphore = asyncio.Semaphore(self.batch_size)

        def _score_one(query: str, contexts: list[str]) -> float:
            self._relevance_limiter.wait_if_needed()
            user_content = f"Question: {query}\n\nContexts:\n" + "\n".join(contexts)
            messages = build_messages(_RELEVANCE_SYSTEM, user_content)
            try:
                resp = self.llm.chat.complete(model=self.model, messages=messages)
            except Exception:
                logger.warning("context_relevance LLM call failed for query=%r", query[:60])
                return float("nan")
            content = resp.choices[0].message.content or ""
            score = parse_yes_no(content)
            return score if score is not None else float("nan")

        async def _limited(query: str, contexts: list[str]) -> float:
            async with semaphore:
                return await loop.run_in_executor(None, _score_one, query, contexts)

        return list(await asyncio.gather(*[_limited(q, ctx) for q, ctx in zip(queries, contexts_list)]))

    async def _evaluate_faithfulness_batch(
        self, queries: list[str], answers: list[str], contexts_list: list[list[str]]
    ) -> list[float]:
        loop = asyncio.get_running_loop()
        semaphore = asyncio.Semaphore(self.batch_size)

        def _score_one(query: str, answer: str, contexts: list[str]) -> float:
            self._faithfulness_limiter.wait_if_needed()
            user_content = (
                f"Question: {query}\n\nAnswer: {answer}\n\nContexts:\n" + "\n".join(contexts)
            )
            messages = build_messages(_FAITHFULNESS_SYSTEM, user_content)
            try:
                resp = self.llm.chat.complete(model=self.model, messages=messages)
            except Exception:
                logger.warning("faithfulness LLM call failed for query=%r", query[:60])
                return float("nan")
            content = resp.choices[0].message.content or ""
            return _parse_likert_score(content)

        async def _limited(query: str, answer: str, contexts: list[str]) -> float:
            async with semaphore:
                return await loop.run_in_executor(None, _score_one, query, answer, contexts)

        return list(await asyncio.gather(*[_limited(q, a, ctx) for q, a, ctx in zip(queries, answers, contexts_list)]))

    def evaluate_batch(
        self,
        queries: list[str],
        answers: list[str | None],
        contexts_list: list[list[Chunk]],
        expected_answers: list[str | None] | None = None,
    ) -> list[dict[str, float]]:
        """Evaluate multiple query-answer pairs (sync wrapper)."""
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
        """Evaluate multiple query-answer pairs (async)."""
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
        """Evaluate full dataset using LLM-as-judge metrics (ViDoRe V3 or HotpotQA)."""
        if dataset_type == "vidore_v3":
            mapper = self.map_vidore_v3
        elif dataset_type == "hotpotqa":
            mapper = self.map_hotpotqa
        else:
            raise ValueError(f"Unsupported dataset_type: {dataset_type}")

        mapped_items = [mapper(item) for item in dataset_items]
        queries = [item["query"] for item in mapped_items]
        answers = [item["answer"] for item in mapped_items]
        contexts = [item["context"] for item in mapped_items]
        expected_answers = [item["expected_answer"] for item in mapped_items]

        contexts_list = [[_StringChunk(ctx)] for ctx in contexts]

        eval_results = self.evaluate_batch(queries, answers, contexts_list, expected_answers)

        for item, result in zip(dataset_items, eval_results):
            item["e2graph_ragas_scores"] = result

        return dataset_items
