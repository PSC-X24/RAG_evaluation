"""Evaluate RAG outputs with an LLM-as-judge prompt.

Default :func:`binary_score` behavior is a **stub** (no LLM call). Pass
``use_llm=True`` and a real :class:`~src.components.inference.llm_client.LLMClient`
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

from src.components.inference.llm_client import LLMClient
from src.core.models import Chunk
from src.utils.inference import RateLimiter

# Thread-safe rate limiter for batch API calls
# 0.7 calls/sec = 1.43 second minimum interval between consecutive API calls
_rate_limiter = RateLimiter(max_calls_per_second=0.7)

_PROMPT_DIR = Path(__file__).resolve().parent / "prompt"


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
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"[CHUNK {i}]\n{chunk}")
    return "\n\n---\n\n".join(lines)


def stub_binary_score(
    query: str,
    answer: str,
    chunks: list[Chunk],
    *,
    llm: LLMClient | None = None,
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
        "Use binary_score(..., use_llm=True) with a configured LLMClient for real judging.",
        UserWarning,
        stacklevel=2,
    )
    return 1.0


def binary_score(
    query: str,
    answer: str,
    chunks: list[Chunk],
    llm: LLMClient | None = None,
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
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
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
    llm: LLMClient | None = None,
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
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    resp = llm.chat.complete(model=model, messages=messages)
    raw = resp.choices[0].message.content
    if raw is None:
        return 0.0
    scores = _parse_yes_no_list(str(raw), expected_count=len(chunks))
    if scores is None:
        return 0.0
    return sum(scores) / len(scores)


def binary_score_batch(
    queries: list[str],
    answers: list[str],
    chunks_list: list[list[str]],
    llm: LLMClient,
    *,
    batch_size: int = 5,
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

    def _score_single(q: str, a: str, chunks: list[str]) -> float:
        """Score a single Q-A pair with retry logic (5 attempts max).
        
        Retries up to 5 times on failure. If all attempts fail, raises the exception.
        """

        # Create Chunk-like objects from strings
        def make_chunk_obj(content: str):
            class ChunkObj:
                def get_content(self) -> str:
                    return content

            return ChunkObj()

        chunk_objs = [make_chunk_obj(c) for c in chunks]
        max_retries = 5
        last_error = None
        
        for attempt in range(1, max_retries + 1):
            try:
                # Apply rate limiting (thread-safe) before making API call
                _rate_limiter.wait_if_needed()

                score = binary_score(q, a, chunk_objs, llm=llm, use_llm=True, model=model, prompt_path=path)
                return score
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    warnings.warn(
                        f"Error scoring Q-A pair (attempt {attempt}/{max_retries}): {e}. Retrying...",
                        UserWarning,
                        stacklevel=3,
                    )
                    # Small backoff before retry
                    time.sleep(0.5 * attempt)
                else:
                    # All retries exhausted, raise the exception
                    raise ValueError(
                        f"Failed to score Q-A pair after {max_retries} attempts. Last error: {e}"
                    ) from e

    all_scores: list[float] = [0.0] * len(queries)
    futures_to_indices: dict = {}

    # Launch concurrent API calls with ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        for idx, (q, a, chunks) in enumerate(zip(queries, answers, chunks_list)):
            future = executor.submit(_score_single, q, a, chunks)
            futures_to_indices[future] = idx

        # Collect results as they complete (maintaining order)
        for future in as_completed(futures_to_indices):
            try:
                score = future.result()
                idx = futures_to_indices[future]
                all_scores[idx] = score
            except Exception as e:
                warnings.warn(
                    f"Future resolution failed: {e}. Returning 0.0.",
                    UserWarning,
                    stacklevel=2,
                )
                idx = futures_to_indices[future]
                all_scores[idx] = 0.0

    return all_scores


def per_chunk_hit_score_batch(
    queries: list[str],
    answers: list[str],
    chunks_list: list[list[str]],
    llm: LLMClient,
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
        batch_size: Max concurrent API calls (default: 5).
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

    def _score_single(q: str, a: str, chunks: list[str]) -> float:
        """Score a single Q-A pair with retry logic (5 attempts max).
        
        Retries up to 5 times on failure. If all attempts fail, raises the exception.
        """
        max_retries = 5
        last_error = None
        
        for attempt in range(1, max_retries + 1):
            try:
                # Apply rate limiting (thread-safe) before making API call
                _rate_limiter.wait_if_needed()

                score = per_chunk_hit_score(
                    query=q,
                    answer=a,
                    chunks=chunks,
                    llm=llm,
                    use_llm=True,
                    model=model,
                    prompt_path=prompt_path,
                )
                print(score)
                return score
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    warnings.warn(
                        f"Error scoring Q-A pair (attempt {attempt}/{max_retries}): {e}. Retrying...",
                        UserWarning,
                        stacklevel=3,
                    )
                    # Small backoff before retry
                    time.sleep(0.5 * attempt)
                else:
                    # All retries exhausted, raise the exception
                    raise ValueError(
                        f"Failed to score Q-A pair after {max_retries} attempts. Last error: {e}"
                    ) from e

    all_scores: list[float] = [0.0] * len(queries)
    futures_to_indices: dict = {}
    total = len(queries)
    completed = 0

    def _render_progress(done: int, total_count: int, width: int = 30) -> str:
        if total_count <= 0:
            return "[" + "-" * width + "] 0/0"
        filled = int(width * done / total_count)
        bar = "#" * filled + "-" * (width - filled)
        return f"[{bar}] {done}/{total_count}"

    # Launch concurrent API calls with ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        for idx, (q, a, chunks) in enumerate(zip(queries, answers, chunks_list)):
            future = executor.submit(_score_single, q, a, chunks)
            futures_to_indices[future] = idx

        # Collect results as they complete (maintaining order)
        for future in as_completed(futures_to_indices):
            try:
                score = future.result()
                idx = futures_to_indices[future]
                all_scores[idx] = score
            except Exception as e:
                warnings.warn(
                    f"Future resolution failed: {e}. Returning 0.0.",
                    UserWarning,
                    stacklevel=2,
                )
                idx = futures_to_indices[future]
                all_scores[idx] = 0.0

                completed += 1
                sys.stdout.write("\r" + _render_progress(completed, total))
                sys.stdout.flush()

            if total:
                sys.stdout.write("\n")
                sys.stdout.flush()

    return all_scores
