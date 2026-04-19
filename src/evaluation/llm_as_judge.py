"""Evaluate RAG outputs with an LLM-as-judge prompt.

Default :func:`binary_score` behavior is a **stub** (no LLM call). Pass
``use_llm=True`` and a real provider implementing
:class:`~src.core.architecture.llm_client.LLMClientBase`
for production judging. A future root ``config.yaml`` may hold default model and
prompt paths (see CONTRIBUTING.md); until then use arguments and environment.
"""

from __future__ import annotations

import json
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.core.architecture.llm_client import LLMClientBase
from src.core.models import Chunk
from src.utils.inference import RateLimiter
from src.evaluation.batch_executor import BatchExecutor

# Thread-safe rate limiter for batch API calls
# 0.7 calls/sec = 1.43 second minimum interval between consecutive API calls
_rate_limiter = RateLimiter(max_calls_per_second=0.7)
_batch_executor_factory = lambda batch_size=5, show_progress=False: BatchExecutor(
    _rate_limiter, batch_size=batch_size, max_retries=_DEFAULT_RETRY_ATTEMPTS, show_progress=show_progress
)

_PROMPT_DIR = Path(__file__).resolve().parent / "prompt"

# Metric name constants
CONTEXT_RELEVANCE = "context_relevance"
FAITHFULNESS = "faithfulness"
ANSWER_CORRECTNESS = "answer_correctness"

# Batch processing constants
_DEFAULT_BATCH_SIZE = 5
_DEFAULT_RETRY_ATTEMPTS = 3
_DEFAULT_BINARY_RETRY_ATTEMPTS = 5
_RETRY_BACKOFF_FACTOR = 0.2  # multiply by attempt number
_LONG_RETRY_BACKOFF_FACTOR = 0.5  # for longer-running operations
_PROGRESS_BAR_WIDTH = 30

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
    data = json.loads(path.read_text(encoding="utf-8"))
    system = str(data["system"])
    user_template = str(data["user_template"])
    return system, user_template


def _load_per_chunk_prompts(path: Path) -> tuple[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    system = str(data["system_per_chunk"])
    user_template = str(data["user_template_per_chunk"])
    return system, user_template


def _parse_yes_no(text: str) -> float | None:
    """Return 1.0 for YES-style, 0.0 for NO-style, or None if unclear."""
    cleaned = text.strip().upper()
    if not cleaned:
        return None
    if re.search(r"\bYES\b", cleaned) and not re.search(r"\bNO\b", cleaned):
        return 1.0
    if re.search(r"\bNO\b", cleaned) and not re.search(r"\bYES\b", cleaned):
        return 0.0
    return None


def _parse_yes_no_list(text: str, expected_count: int) -> list[float] | None:
    """Return list of 1.0/0.0 for YES/NO entries or None if invalid.

    Accepts either numbered lines ("1: YES") or a JSON array of strings.
    """
    cleaned = text.strip()
    if not cleaned:
        return None

    if cleaned.startswith("["):
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, list) or expected_count != len(data):
            return None
        scores: list[float] = []
        for item in data:
            if not isinstance(item, str):
                return None
            score = _parse_yes_no(item)
            if score is None:
                return None
            scores.append(score)
        return scores

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    scores: list[float] = []
    for line in lines:
        match = re.match(r"^(\d+)\s*[:\.)-]\s*(YES|NO)\b", line, flags=re.IGNORECASE)
        if not match:
            return None
        score = _parse_yes_no(match.group(2))
        if score is None:
            return None
        scores.append(score)

    if expected_count != len(scores):
        return None
    return scores


def _format_chunks_text(chunks: list[str]) -> str:
    """Format chunks as formatted text with indices."""
    lines = [f"[CHUNK {i}]\n{chunk}" for i, chunk in enumerate(chunks, start=1)]
    return "\n\n---\n\n".join(lines)


def _build_messages(system_prompt: str, user_content: str) -> list[dict[str, str]]:
    """Build a message list for LLM API calls.
    
    Args:
        system_prompt: System role message.
        user_content: User role message content.
    
    Returns:
        List of message dicts with role and content.
    """
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def _batch_execute(
    score_fn,
    items: list,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    max_retries: int = _DEFAULT_RETRY_ATTEMPTS,
    default_score: float = _DEFAULT_RELEVANCE_SCORE,
    show_progress: bool = False,
) -> list[float]:
    """Common pattern for executing batch operations with ThreadPoolExecutor.
    
    Handles concurrent execution, retry logic, rate limiting, and progress reporting.
    
    Rate limiting is enforced at the batch level (before submitting tasks to the thread pool)
    rather than inside individual worker threads. This prevents lock contention and enables
    true parallelism: 5 concurrent operations complete in ~2 seconds (not 10).
    
    Args:
        score_fn: Function that takes a single item and returns a score.
        items: List of items to process.
        batch_size: Max concurrent operations.
        max_retries: Max retry attempts per item.
        default_score: Score to use on failure.
        show_progress: Whether to display progress bar.
    
    Returns:
        List of scores in same order as items.
    """
    if not items:
        return []

    # Apply rate limiting once for the entire batch BEFORE submitting to thread pool.
    # This ensures parallelism: batch of N items waits ~1/(rate_limit) seconds once,
    # then all N workers execute concurrently without lock contention.
    # Previously: 5 threads each called wait_if_needed() inside the lock, serializing them.
    # Now: one call to wait_for_batch() before submitting, then parallelism is free.
    _rate_limiter.wait_for_batch(len(items))

    def _score_with_retry(item):
        """Score single item with retry logic."""
        for attempt in range(1, max_retries + 1):
            try:
                return score_fn(item)
            except Exception as e:
                if attempt < max_retries:
                    backoff = _RETRY_BACKOFF_FACTOR * attempt
                    time.sleep(backoff)
                else:
                    # Log but don't raise - return default instead
                    return default_score
        return default_score

    all_scores = [default_score] * len(items)
    futures_to_indices = {}
    completed = 0
    total = len(items)

    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        # Submit all tasks
        for idx, item in enumerate(items):
            future = executor.submit(_score_with_retry, item)
            futures_to_indices[future] = idx

        # Collect results as they complete
        for future in as_completed(futures_to_indices):
            try:
                score = future.result()
                idx = futures_to_indices[future]
                all_scores[idx] = score
            except Exception:
                idx = futures_to_indices[future]
                all_scores[idx] = default_score

            if show_progress:
                completed += 1
                _render_progress(completed, total)

    if show_progress and total > 0:
        sys.stdout.write("\n")
        sys.stdout.flush()

    return all_scores


def _render_progress(completed: int, total: int, width: int = _PROGRESS_BAR_WIDTH) -> None:
    """Render ASCII progress bar."""
    if total <= 0:
        return
    filled = int(width * completed / total)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\r[{bar}] {completed}/{total}")
    sys.stdout.flush()


def _build_messages(system_prompt: str, user_content: str) -> list[dict[str, str]]:
    """Build a message list for LLM API calls.
    
    Args:
        system_prompt: System role message.
        user_content: User role message content.
    
    Returns:
        List of message dicts with role and content.
    """
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def _format_context_from_chunks(chunks: list[Chunk]) -> str:
    """Format chunks as context string.
    
    Args:
        chunks: List of Chunk objects.
    
    Returns:
        Formatted context string.
    """
    return "\n\n---\n\n".join(c.get_content() for c in chunks)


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
    context = "\n\n---\n\n".join(c.get_content() for c in chunks)
    user_content = user_template.format(query=query, answer=answer, context=context)
    messages = _build_messages(system, user_content)
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0
    score = _parse_yes_no(str(raw))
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
    context = _format_chunks_text(chunks)
    user_content = user_template.format(
        query=query,
        answer=answer,
        context=context,
        chunk_count=len(chunks),
    )
    messages = _build_messages(system, user_content)
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0
    scores = _parse_yes_no_list(str(raw), expected_count=len(chunks))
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

    context_text = _format_context_from_chunks(context)
    user_content = (
        f"Query: {query}\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Is the retrieved context relevant to answering the query? Respond YES or NO."
    )
    messages = _build_messages(CONTEXT_RELEVANCE_SYSTEM, user_content)
    
    # Apply rate limiting before API call
    _rate_limiter.wait_if_needed()
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0
    score = _parse_yes_no(str(raw))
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

    context_text = _format_chunks_text([c.get_content() for c in context])
    user_content = (
        f"Query: {query}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Answer: {answer}\n\n"
        f"On a scale 1-5, how faithfully does the answer align with the context?\n"
        f"1=contradicts context, 5=fully supported by context.\n"
        f"Provide chain-of-thought reasoning, then state your rating (1-5)."
    )
    messages = _build_messages(FAITHFULNESS_SYSTEM, user_content)
    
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
    messages = _build_messages(ANSWER_CORRECTNESS_SYSTEM, user_content)
    
    # Apply rate limiting before API call
    _rate_limiter.wait_if_needed()
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0
    score = _parse_yes_no(str(raw))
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

    def _score_single(args) -> float:
        """Score single Q-A pair."""
        query, answer, chunks = args
        try:
            # Create Chunk-like objects from strings
            class ChunkObj:
                def __init__(self, content: str):
                    self.content = content

                def get_content(self) -> str:
                    return self.content

            chunk_objs = [ChunkObj(c) for c in chunks]

            return binary_score(query, answer, chunk_objs, llm=llm, use_llm=True, model=model, prompt_path=path)
        except TypeError as e:
            return _DEFAULT_CORRECTNESS_SCORE
        except RuntimeError as e:
            return _DEFAULT_CORRECTNESS_SCORE

    executor = _batch_executor_factory(batch_size=batch_size)
    return executor.execute(
        _score_single,
        list(zip(queries, answers, chunks_list)),
        default_score=_DEFAULT_CORRECTNESS_SCORE,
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

    def _score_single(args) -> float:
        """Score single Q-A pair."""
        query, answer, chunks = args
        try:
            return per_chunk_hit_score(
                query=query,
                answer=answer,
                chunks=chunks,
                llm=llm,
                use_llm=True,
                model=model,
                prompt_path=prompt_path,
            )
        except TypeError as e:
            return _DEFAULT_RELEVANCE_SCORE
        except RuntimeError as e:
            return _DEFAULT_RELEVANCE_SCORE

    executor = _batch_executor_factory(batch_size=batch_size, show_progress=True)
    return executor.execute(
        _score_single,
        list(zip(queries, answers, chunks_list)),
        default_score=_DEFAULT_RELEVANCE_SCORE,
    )


def context_relevance_score_batch(
    queries: list[str],
    contexts_list: list[list[Chunk]],
    llm: LLMClientBase,
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    use_llm: bool = True,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
) -> list[float]:
    """Batch evaluate context relevance for multiple queries with API-level parallelism.

    Launches concurrent LLM API calls (up to batch_size in parallel) to evaluate
    context relevance for each query. Each query is evaluated independently.

    Args:
        queries: List of user questions.
        contexts_list: List of context chunk lists (same length as queries).
        llm: LLM client for API calls.
        batch_size: Max concurrent API calls (default: 5).
        use_llm: Must be True; included for API compatibility.
        model: Chat model ID passed to provider (default: mistral-medium).
        prompt_path: Unused (for API compatibility).

    Returns:
        List of scores (0.0-1.0) representing context relevance, in same order as inputs.

    Raises:
        ValueError: If input lists have mismatched lengths.
    """
    if not (len(queries) == len(contexts_list)):
        raise ValueError(
            f"Length mismatch: queries={len(queries)}, contexts_list={len(contexts_list)}"
        )

    if len(queries) == 0:
        return []

    if not use_llm:
        raise ValueError("use_llm must be True for context_relevance_score_batch")

    if llm is None:
        raise ValueError("llm is required for context_relevance_score_batch")

    def _score_single(args) -> float:
        """Score single query-context pair."""
        query, contexts = args
        try:
            return context_relevance_score(
                query=query,
                context=contexts,
                llm=llm,
                use_llm=True,
                model=model,
            )
        except TypeError as e:
            # Catch type errors from LLM issues
            return _DEFAULT_RELEVANCE_SCORE
        except RuntimeError as e:
            # Catch runtime errors from API issues
            return _DEFAULT_RELEVANCE_SCORE

    executor = _batch_executor_factory(batch_size=batch_size)
    return executor.execute(
        _score_single,
        list(zip(queries, contexts_list)),
        default_score=_DEFAULT_RELEVANCE_SCORE,
    )


def faithfulness_score_batch(
    queries: list[str],
    answers: list[str],
    contexts_list: list[list[Chunk]],
    llm: LLMClientBase,
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    use_llm: bool = True,
    model: str = "mistral-medium",
    prompt_path: Path | None = None,
) -> list[float]:
    """Batch evaluate answer faithfulness with API-level parallelism.

    Launches concurrent LLM API calls (up to batch_size in parallel) to evaluate
    faithfulness (1.0-5.0 Likert scale) for each query-answer-context triplet.

    Args:
        queries: List of user questions.
        answers: List of candidate answers (same length as queries).
        contexts_list: List of context chunk lists (same length as queries).
        llm: LLM client for API calls.
        batch_size: Max concurrent API calls (default: 5).
        use_llm: Must be True; included for API compatibility.
        model: Chat model ID passed to provider (default: mistral-medium).
        prompt_path: Unused (for API compatibility).

    Returns:
        List of scores (1.0-5.0 Likert) representing faithfulness, in same order.

    Raises:
        ValueError: If input lists have mismatched lengths.
    """
    if not (len(queries) == len(answers) == len(contexts_list)):
        raise ValueError(
            f"Length mismatch: queries={len(queries)}, answers={len(answers)}, contexts_list={len(contexts_list)}"
        )

    if len(queries) == 0:
        return []

    if not use_llm:
        raise ValueError("use_llm must be True for faithfulness_score_batch")

    if llm is None:
        raise ValueError("llm is required for faithfulness_score_batch")

    def _score_single(args) -> float:
        """Score single query-answer-context triplet."""
        query, answer, contexts = args
        try:
            return faithfulness_score(
                query=query,
                answer=answer,
                context=contexts,
                llm=llm,
                use_llm=True,
                model=model,
            )
        except TypeError as e:
            return _NEUTRAL_FAITHFULNESS_SCORE
        except RuntimeError as e:
            return _NEUTRAL_FAITHFULNESS_SCORE

    executor = _batch_executor_factory(batch_size=batch_size)
    return executor.execute(
        _score_single,
        list(zip(queries, answers, contexts_list)),
        default_score=_NEUTRAL_FAITHFULNESS_SCORE,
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

    def _score_single(args) -> float:
        """Score single query-answer pair."""
        query, answer, expected_answer = args
        try:
            return answer_correctness_score(
                query=query,
                answer=answer,
                expected_answer=expected_answer,
                llm=llm,
                use_llm=True,
                model=model,
            )
        except TypeError as e:
            return _DEFAULT_CORRECTNESS_SCORE
        except RuntimeError as e:
            return _DEFAULT_CORRECTNESS_SCORE

    executor = _batch_executor_factory(batch_size=batch_size)
    return executor.execute(
        _score_single,
        list(zip(queries, answers, expected_answers)),
        default_score=_DEFAULT_CORRECTNESS_SCORE,
    )
