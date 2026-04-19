"""Evaluate RAG outputs with an LLM-as-judge prompt.

Default :func:`binary_score` behavior is a **stub** (no LLM call). Pass
``use_llm=True`` and a real provider implementing
:class:`~src.core.architecture.llm_client.LLMClientBase`
for production judging. A future root ``config.yaml`` may hold default model and
prompt paths (see CONTRIBUTING.md); until then use arguments and environment.

**RAGAS Integration Note:**
This module provides custom per-item LLM scoring functions. For evaluation pipelines
that need faithfulness_score_batch() and context_relevance_score_batch(), use the
official RAGAS implementations via :module:`e2graph_ragas_evaluator` instead. Only
answer_correctness_score_batch() is custom (RAGAS doesn't provide this metric).
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Optional

from src.core.architecture.llm_client import LLMClientBase
from src.core.models import Chunk
from src.utils.inference import RateLimiter, AdaptiveRateLimiter, get_global_coordinator, RateLimitCoordinator
from src.evaluation.batch_executor import BatchExecutor, _DEFAULT_BATCH_SIZE, _DEFAULT_RETRY_ATTEMPTS
from src.evaluation.llm_parsing_utils import (
    parse_yes_no,
    parse_yes_no_list,
    format_chunks_text,
    build_messages,
    format_context_from_chunks,
)

logger = logging.getLogger(__name__)

# Thread-safe rate limiter for batch API calls
# 0.7 calls/sec = 1.43 second minimum interval between consecutive API calls
_rate_limiter = AdaptiveRateLimiter(max_calls_per_second=0.7)

# Global coordinator (lazy initialization to avoid test pollution)
_coordinator: Optional["RateLimitCoordinator"] = None
_coordinator_lock = threading.Lock()  # Protect lazy initialization
_evaluator_id = "llm_as_judge"


def _get_coordinator() -> "RateLimitCoordinator":
    """Get or create global coordinator (lazy initialization, thread-safe).
    
    Defers registration to first use to avoid test pollution and global state
    at import time. Uses double-checked locking pattern to ensure single
    coordinator instance across concurrent threads.
    
    Returns:
        Singleton RateLimitCoordinator instance with llm_as_judge registered.
    """
    global _coordinator
    if _coordinator is None:
        with _coordinator_lock:
            if _coordinator is None:
                _coordinator = get_global_coordinator(global_max_calls_per_second=2.0, debug=False)
                _coordinator.register_evaluator(_evaluator_id)
    return _coordinator


# Batch executor factory with optional rate limiter (defaults to global for backward compatibility)
def _batch_executor_factory(
    batch_size: int = 5,
    show_progress: bool = False,
    rate_limiter: Optional[RateLimiter] = None
) -> BatchExecutor:
    """Create BatchExecutor with optional rate limiter override.
    
    Args:
        batch_size: Max concurrent operations.
        show_progress: Whether to display progress bar.
        rate_limiter: Optional RateLimiter instance. If None, uses global _rate_limiter
                      (adaptive rate limiter shared across batch operations).
    
    Returns:
        Configured BatchExecutor instance with coordinator for metrics tracking.
    
    Raises:
        TypeError: If rate_limiter is provided but not a RateLimiter instance.
    """
    limiter = rate_limiter if rate_limiter is not None else _rate_limiter
    if not isinstance(limiter, RateLimiter):
        raise TypeError(f"rate_limiter must be RateLimiter or None, got {type(limiter).__name__}")
    coordinator = _get_coordinator()  # Lazy initialization on first use
    return BatchExecutor(
        limiter,
        batch_size=batch_size,
        max_retries=_DEFAULT_RETRY_ATTEMPTS,
        show_progress=show_progress,
        coordinator=coordinator,
        evaluator_id=_evaluator_id,
    )

_PROMPT_DIR = Path(__file__).resolve().parent / "prompt"

# Metric name constants
CONTEXT_RELEVANCE = "context_relevance"
FAITHFULNESS = "faithfulness"
ANSWER_CORRECTNESS = "answer_correctness"


def _generic_batch_score(
    items: list,
    score_fn,
    default_score: float,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    show_progress: bool = False,
    rate_limiter: Optional[RateLimiter] = None,
) -> list[float]:
    """Generic batch scoring helper for reusable batch execution pattern.
    
    Implements common batch workflow: validation, error handling, progress reporting,
    rate limiting coordination. Used by binary_score_batch, per_chunk_hit_score_batch,
    and answer_correctness_score_batch.
    
    Args:
        items: List of (query, answer, context) tuples to score.
        score_fn: Scoring function that takes a tuple and returns float score.
        default_score: Score to return on exception.
        batch_size: Max concurrent API calls.
        show_progress: Whether to show progress bar.
        rate_limiter: Optional RateLimiter instance.
    
    Returns:
        List of scores in same order as items.
    """
    if not items:
        return []
    
    def _score_single(item) -> float:
        """Wrapper with exception handling."""
        try:
            return score_fn(item)
        except (TypeError, RuntimeError) as e:
            logger.warning(f"Batch scoring failed: {type(e).__name__}: {e}. Using default score {default_score}.")
            return default_score
    
    executor = _batch_executor_factory(batch_size=batch_size, show_progress=show_progress, rate_limiter=rate_limiter)
    return executor.execute(_score_single, items, default_score)

# Batch processing constants (batch execution params imported from batch_executor for single source of truth)
# _DEFAULT_BATCH_SIZE and _DEFAULT_RETRY_ATTEMPTS imported from batch_executor above
_DEFAULT_BINARY_RETRY_ATTEMPTS = 5

# Error default values (should be consistent with metric semantics)
_DEFAULT_RELEVANCE_SCORE = 0.0  # Binary: no relevance
_DEFAULT_FAITHFULNESS_SCORE = 0.0  # Binary: not faithful
_DEFAULT_CORRECTNESS_SCORE = 0.0  # Binary: not correct
_NEUTRAL_FAITHFULNESS_SCORE = 3.0  # Likert scale neutral value (1-5 range)

# System prompt templates
CONTEXT_RELEVANCE_SYSTEM = "Expert information retrieval evaluator. Evaluate based on relevance only."
FAITHFULNESS_SYSTEM = (
    "Expert evaluator. Assess whether the answer is supported by context. "
    "Provide reasoning, then final score."
)
ANSWER_CORRECTNESS_SYSTEM = (
    "Expert evaluator. Compare answers for factual correctness. "
    "Evaluate based on factual alignment only; ignore presentation."
)


def _default_prompt_path() -> Path:
    return _PROMPT_DIR / "en.json"


def _load_prompts(path: Path) -> tuple[str, str]:
    """Load prompts from JSON file with error handling.
    
    Args:
        path: Path to JSON file with 'system' and 'user_template' keys.
    
    Returns:
        Tuple of (system_prompt, user_template).
    
    Raises:
        FileNotFoundError: If file does not exist.
        json.JSONDecodeError: If file is not valid JSON.
        KeyError: If required keys are missing.
    """
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
    except FileNotFoundError:
        logger.error(f"Prompt file not found: {path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in prompt file {path}: {e}")
        raise
    
    try:
        system = str(data["system"])
        user_template = str(data["user_template"])
    except KeyError as e:
        logger.error(f"Missing required key in prompt file {path}: {e}")
        raise
    
    return system, user_template


def _load_per_chunk_prompts(path: Path) -> tuple[str, str]:
    """Load per-chunk prompts from JSON file with error handling.
    
    Args:
        path: Path to JSON file with 'system_per_chunk' and 'user_template_per_chunk' keys.
    
    Returns:
        Tuple of (system_prompt, user_template).
    
    Raises:
        FileNotFoundError: If file does not exist.
        json.JSONDecodeError: If file is not valid JSON.
        KeyError: If required keys are missing.
    """
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
    except FileNotFoundError:
        logger.error(f"Prompt file not found: {path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in prompt file {path}: {e}")
        raise
    
    try:
        system = str(data["system_per_chunk"])
        user_template = str(data["user_template_per_chunk"])
    except KeyError as e:
        logger.error(f"Missing required key in prompt file {path}: {e}")
        raise
    
    return system, user_template


def stub_binary_score(
    query: str,
    answer: str,
    chunks: list[Chunk],
    *,
    llm: LLMClientBase | None = None,
) -> float:
    """Explicit no-op judge: always returns ``1.0`` and warns.

    Use :func:`binary_score` with ``use_llm=True`` when you want a real LLM call.
    The ``llm`` argument is accepted for call-shape compatibility but ignored.

    Args:
        query: User question (unused in stub).
        answer: Candidate answer (unused in stub).
        chunks: Retrieved chunks (unused in stub).
        llm: Ignored.

    Returns:
        Always ``1.0``.

    """
    warnings.warn(
        "stub_binary_score does not call an LLM; it always returns 1.0. "
        "Use binary_score(..., use_llm=True) with a configured provider client for real judging.",
        UserWarning,
        stacklevel=2,
    )
    return 1.0


def binary_score(
    query: str,
    answer: str,
    chunks: list[Chunk],
    llm: LLMClientBase | None = None,
    *,
    use_llm: bool = False,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
) -> float:
    """Judge whether retrieved chunks support the answer.

    With ``use_llm=False`` (default), delegates to :func:`stub_binary_score` (no API
    cost). With ``use_llm=True``, loads prompts from JSON and calls the LLM.

    Args:
        query: User question.
        answer: Candidate answer to judge.
        chunks: Retrieved chunks shown as context.
        llm: Required when ``use_llm=True``.
        use_llm: If True, run the real judge; if False, stub behavior.
        model: Chat model id passed to the provider (only if ``use_llm=True``).
        prompt_path: JSON with ``system`` and ``user_template`` keys; default is
            ``src/evaluation/prompt/en.json``. Must exist when ``use_llm=True``.

    Returns:
        ``1.0`` / ``0.0`` from the model when ``use_llm=True``; stub returns ``1.0``.
        Ambiguous model output is treated as ``0.0``.

    Raises:
        FileNotFoundError: If ``use_llm=True`` and the prompt file is missing.
        ValueError: If ``use_llm=True`` but ``llm`` is None.

    """
    if not use_llm:
        return stub_binary_score(query, answer, chunks, llm=llm)

    if llm is None:
        raise ValueError("llm is required when use_llm=True")

    path = prompt_path or _default_prompt_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Judge prompt file not found: {path}. "
            "Pass prompt_path= to an existing JSON file, or add the default under src/evaluation/prompt/."
        )

    system, user_template = _load_prompts(path)
    context = format_context_from_chunks(chunks)
    user_content = user_template.format(query=query, answer=answer, context=context)
    messages = build_messages(system, user_content)
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0
    score = parse_yes_no(str(raw))
    return 1.0 if score == 1.0 else 0.0


def per_chunk_hit_score(
    query: str,
    answer: str,
    chunks: list[str],
    llm: LLMClientBase | None = None,
    *,
    use_llm: bool = False,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
) -> float:
    """Judge per-chunk relevance and return the average YES ratio.

    The LLM must answer YES/NO for each chunk, in order, in a single call.
    The returned score is the fraction of YES answers (0.0 to 1.0).
    """
    if not use_llm:
        raise ValueError("use_llm must be True for per_chunk_hit_score")

    if llm is None:
        raise ValueError("llm is required when use_llm=True")

    if not chunks:
        return 0.0

    path = prompt_path or _default_prompt_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Judge prompt file not found: {path}. "
            "Pass prompt_path= to an existing JSON file, or add the default under src/evaluation/prompt/."
        )

    system, user_template = _load_per_chunk_prompts(path)
    context = format_chunks_text(chunks)
    user_content = user_template.format(
        query=query,
        answer=answer,
        context=context,
        chunk_count=len(chunks),
    )
    messages = build_messages(system, user_content)
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0
    scores = parse_yes_no_list(str(raw), expected_count=len(chunks))
    if scores is None:
        return 0.0
    return sum(scores) / len(scores)


def context_relevance_score(
    query: str,
    context: list[Chunk],
    llm: LLMClientBase | None = None,
    *,
    use_llm: bool = False,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
) -> float:
    """Judge if retrieved context is relevant to the query (binary, reference-free).

    This metric evaluates whether the context addresses the query without requiring
    a ground-truth answer.

    Args:
        query: User question.
        context: Retrieved chunks.
        llm: Required when ``use_llm=True``.
        use_llm: If False, returns stub 1.0 with warning.
        model: Chat model id passed to provider.
        prompt_path: Unused (for API compatibility with other judges).

    Returns:
        ``1.0`` if context is relevant, ``0.0`` otherwise.
    """
    if not use_llm:
        warnings.warn(
            "context_relevance_score with use_llm=False is a stub returning 1.0. "
            "Use use_llm=True with a configured LLM provider for real evaluation.",
            UserWarning,
            stacklevel=2,
        )
        return 1.0

    if llm is None:
        raise ValueError("llm is required when use_llm=True")

    context_text = format_context_from_chunks(context)
    user_content = (
        f"Query: {query}\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Is the retrieved context relevant to answering the query? Respond YES or NO."
    )
    messages = build_messages(CONTEXT_RELEVANCE_SYSTEM, user_content)
    
    # Apply rate limiting before API call
    _rate_limiter.wait_if_needed()
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0
    score = parse_yes_no(str(raw))
    return 1.0 if score == 1.0 else 0.0


def faithfulness_score(
    query: str,
    answer: str,
    context: list[Chunk],
    llm: LLMClientBase | None = None,
    *,
    use_llm: bool = False,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
) -> float:
    """Judge faithfulness of answer to context using Likert-5 scale with chain-of-thought.

    Returns average of per-chunk faithfulness scores (1.0-5.0).

    Args:
        query: User question.
        answer: Candidate answer.
        context: Retrieved chunks.
        llm: Required when ``use_llm=True``.
        use_llm: If False, returns stub 3.0 with warning.
        model: Chat model id passed to provider.
        prompt_path: Unused (for API compatibility with other judges).

    Returns:
        Average faithfulness score (1.0-5.0); 1=contradicts, 5=fully supported.
    """
    if not use_llm:
        warnings.warn(
            "faithfulness_score with use_llm=False is a stub returning 3.0. "
            "Use use_llm=True with a configured LLM provider for real evaluation.",
            UserWarning,
            stacklevel=2,
        )
        return 3.0

    if llm is None:
        raise ValueError("llm is required when use_llm=True")

    if not context:
        return 0.0

    context_text = format_chunks_text([c.get_content() for c in context])
    user_content = (
        f"Query: {query}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Answer: {answer}\n\n"
        f"On a scale 1-5, how faithfully does the answer align with the context?\n"
        f"1=contradicts context, 5=fully supported by context.\n"
        f"Provide chain-of-thought reasoning, then state your rating (1-5)."
    )
    messages = build_messages(FAITHFULNESS_SYSTEM, user_content)
    
    # Apply rate limiting before API call
    _rate_limiter.wait_if_needed()
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0

    # Extract Likert score (1-5) from response
    match = re.search(r"[1-5]", str(raw))
    if match:
        try:
            return float(match.group())
        except ValueError:
            return 0.0
    return 0.0


def answer_correctness_score(
    query: str,
    answer: str,
    expected_answer: str,
    llm: LLMClientBase | None = None,
    *,
    use_llm: bool = False,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
) -> float:
    """Judge if generated answer matches expected answer (binary).

    Args:
        query: User question.
        answer: Generated answer.
        expected_answer: Ground-truth answer.
        llm: Required when ``use_llm=True``.
        use_llm: If False, returns stub 1.0 with warning.
        model: Chat model id passed to provider.
        prompt_path: Unused (for API compatibility with other judges).

    Returns:
        ``1.0`` if answer is correct, ``0.0`` otherwise.
    """
    if not use_llm:
        warnings.warn(
            "answer_correctness_score with use_llm=False is a stub returning 1.0. "
            "Use use_llm=True with a configured LLM provider for real evaluation.",
            UserWarning,
            stacklevel=2,
        )
        return 1.0

    if llm is None:
        raise ValueError("llm is required when use_llm=True")

    user_content = (
        f"Query: {query}\n\n"
        f"Expected Answer: {expected_answer}\n\n"
        f"Generated Answer: {answer}\n\n"
        f"Is the generated answer factually correct? Respond YES or NO."
    )
    messages = build_messages(ANSWER_CORRECTNESS_SYSTEM, user_content)
    
    # Apply rate limiting before API call
    _rate_limiter.wait_if_needed()
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0
    score = parse_yes_no(str(raw))
    return 1.0 if score == 1.0 else 0.0


def binary_score_batch(
    queries: list[str],
    answers: list[str],
    chunks_list: list[list[str]],
    llm: LLMClientBase,
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    use_llm: bool = True,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
    rate_limiter: RateLimiter | None = None,
) -> list[float]:
    """Batch judge multiple query-answer pairs with API-level parallelism.

    Launches concurrent LLM API calls for each Q-A pair (up to batch_size calls
    in parallel). Each pair is judged independently, then results are collected
    and returned in the same order as inputs.

    IMPORTANT: This function launches independent concurrent calls to the LLM API.
    It is NOT prompt-level batching (combining multiple Q-As into single prompt).
    Each Q-A pair makes its own independent API call. The concurrent nature allows
    latency reduction: 5 calls in parallel complete in ~1x time vs 5x time sequentially.

    Args:
        queries: List of user questions.
        answers: List of candidate answers (same length as queries).
        chunks_list: List of chunk lists, one per query (same length as queries).
        llm: LLM client for API calls.
        batch_size: Max concurrent API calls (default: 5).
        use_llm: Must be True; included for API compatibility.
        model: Chat model ID passed to provider.
        prompt_path: JSON with judge prompts; default is src/evaluation/prompt/en.json.

    Returns:
        List of 1.0/0.0 scores in the same order as inputs.

    Raises:
        ValueError: If input lists have mismatched lengths or use_llm is False.
        FileNotFoundError: If prompt_path is missing.
    """
    if not use_llm:
        raise ValueError("use_llm must be True for binary_score_batch")

    if llm is None:
        raise ValueError("llm is required for binary_score_batch")

    if not (len(queries) == len(answers) == len(chunks_list)):
        raise ValueError(
            f"Length mismatch: queries={len(queries)}, answers={len(answers)}, chunks_list={len(chunks_list)}"
        )

    if len(queries) == 0:
        return []

    path = prompt_path or _default_prompt_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Judge prompt file not found: {path}. "
            "Pass prompt_path= to an existing JSON file, or add the default under src/evaluation/prompt/."
        )

    def score_fn(args) -> float:
        """Scoring function for generic batch helper."""
        query, answer, chunks = args
        # Create minimal Chunk-like adapter for string chunks
        class ChunkAdapter:
            def __init__(self, content: str):
                self.content = content
            
            def get_content(self) -> str:
                return self.content
        
        chunk_objs = [ChunkAdapter(c) for c in chunks]
        return binary_score(query, answer, chunk_objs, llm=llm, use_llm=True, model=model, prompt_path=path)

    items = list(zip(queries, answers, chunks_list))
    return _generic_batch_score(
        items,
        score_fn,
        _DEFAULT_CORRECTNESS_SCORE,
        batch_size=batch_size,
        rate_limiter=rate_limiter,
    )


def per_chunk_hit_score_batch(
    queries: list[str],
    answers: list[str],
    chunks_list: list[list[str]],
    llm: LLMClientBase,
    *,
    batch_size: int = 16,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
    rate_limiter: RateLimiter | None = None,
) -> list[float]:
    """Batch score per-chunk relevance with API-level parallelism.

    Launches concurrent LLM API calls (up to batch_size in parallel) to score
    per-chunk relevance for each query-answer pair. Each query is evaluated
    independently in parallel.

    Prints a simple ASCII progress bar as futures complete.

    Args:
        queries: List of user questions.
        answers: List of candidate answers (same length as queries).
        chunks_list: List of chunk lists, one per query (same length as queries).
        llm: LLM client for API calls.
        batch_size: Max concurrent API calls (default: 16).
        model: Chat model ID passed to provider.
        prompt_path: JSON with judge prompts; default is src/evaluation/prompt/en.json.

    Returns:
        List of scores (0.0-1.0) representing average per-chunk hit rate per query,
        in the same order as inputs.

    Raises:
        ValueError: If input lists have mismatched lengths.
    """
    if not (len(queries) == len(answers) == len(chunks_list)):
        raise ValueError(
            f"Length mismatch: queries={len(queries)}, answers={len(answers)}, chunks_list={len(chunks_list)}"
        )

    if len(queries) == 0:
        return []

    def score_fn(args) -> float:
        """Scoring function for generic batch helper."""
        query, answer, chunks = args
        return per_chunk_hit_score(
            query=query,
            answer=answer,
            chunks=chunks,
            llm=llm,
            use_llm=True,
            model=model,
            prompt_path=prompt_path,
        )

    items = list(zip(queries, answers, chunks_list))
    return _generic_batch_score(
        items,
        score_fn,
        _DEFAULT_RELEVANCE_SCORE,
        batch_size=batch_size,
        show_progress=True,
        rate_limiter=rate_limiter,
    )


def answer_correctness_score_batch(
    queries: list[str],
    answers: list[str],
    expected_answers: list[str],
    llm: LLMClientBase,
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    use_llm: bool = True,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
    rate_limiter: RateLimiter | None = None,
) -> list[float]:
    """Batch evaluate answer correctness with API-level parallelism.

    Launches concurrent LLM API calls (up to batch_size in parallel) to evaluate
    answer correctness (0.0 or 1.0) for each query-answer pair against expected answer.

    Args:
        queries: List of user questions.
        answers: List of candidate answers (same length as queries).
        expected_answers: List of ground-truth answers (same length as queries).
        llm: LLM client for API calls.
        batch_size: Max concurrent API calls (default: 5).
        use_llm: Must be True; included for API compatibility.
        model: Chat model ID passed to provider (default: mistral-medium).
        prompt_path: Unused (for API compatibility).

    Returns:
        List of binary scores (0.0 or 1.0), in same order as inputs.

    Raises:
        ValueError: If input lists have mismatched lengths.
    """
    if not (len(queries) == len(answers) == len(expected_answers)):
        raise ValueError(
            f"Length mismatch: queries={len(queries)}, answers={len(answers)}, expected_answers={len(expected_answers)}"
        )

    if len(queries) == 0:
        return []

    if not use_llm:
        raise ValueError("use_llm must be True for answer_correctness_score_batch")

    if llm is None:
        raise ValueError("llm is required for answer_correctness_score_batch")

    def score_fn(args) -> float:
        """Scoring function for generic batch helper."""
        query, answer, expected_answer = args
        return answer_correctness_score(
            query=query,
            answer=answer,
            expected_answer=expected_answer,
            llm=llm,
            use_llm=True,
            model=model,
        )

    items = list(zip(queries, answers, expected_answers))
    return _generic_batch_score(
        items,
        score_fn,
        _DEFAULT_CORRECTNESS_SCORE,
        batch_size=batch_size,
        rate_limiter=rate_limiter,
    )
