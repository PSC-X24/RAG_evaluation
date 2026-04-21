"""LLM-as-judge helpers backed by a local OpenAI-compatible server.

Because the model runs locally, all calls are sequential (no thread pool,
no rate limiter, no batching): every request is sent one at a time.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.components.inference.llm_client import LLMClient
from src.core.models import Chunk

_PROMPT_DIR = Path(__file__).resolve().parent / "prompt"


def _default_prompt_path() -> Path:
    return _PROMPT_DIR / "en.json"


def _load_prompts(path: Path) -> tuple[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return str(data["system"]), str(data["user_template"])


def _load_per_chunk_prompts(path: Path) -> tuple[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return str(data["system_per_chunk"]), str(data["user_template_per_chunk"])


def _parse_yes_no(text: str) -> float | None:
    cleaned = text.strip().upper()
    if not cleaned:
        return None
    if re.search(r"\bYES\b", cleaned) and not re.search(r"\bNO\b", cleaned):
        return 1.0
    if re.search(r"\bNO\b", cleaned) and not re.search(r"\bYES\b", cleaned):
        return 0.0
    return None


def _extract_json_block(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned


def _coerce_score(raw_score: object) -> float | None:
    if isinstance(raw_score, bool):
        return None
    if isinstance(raw_score, (int, float)) and raw_score in (0, 1):
        return float(raw_score)
    if isinstance(raw_score, str):
        stripped = raw_score.strip()
        if stripped in ("0", "1"):
            return float(int(stripped))
    return None


def _parse_per_chunk_scores(text: str, expected_count: int) -> list[float] | None:
    """Parse judge output into a list of 0/1 scores, or ``None`` on error."""
    cleaned = _extract_json_block(text)
    if not cleaned:
        return None

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if isinstance(parsed, dict) and "results" in parsed:
        items = parsed["results"]
    elif isinstance(parsed, list):
        items = parsed
    else:
        return None

    if not isinstance(items, list) or len(items) != expected_count:
        return None

    scores: list[float] = []
    for item in items:
        if not isinstance(item, dict) or "score" not in item:
            return None
        coerced = _coerce_score(item["score"])
        if coerced is None:
            return None
        scores.append(coerced)
    return scores


def _chunk_text(chunk: Chunk | str | dict) -> str:
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, dict):
        content = chunk.get("content")
        if isinstance(content, str):
            return content
        return json.dumps(chunk, ensure_ascii=False, sort_keys=True)
    if hasattr(chunk, "get_content"):
        return str(chunk.get_content())
    return str(chunk)


def _format_chunks_block(chunks: list[Chunk | str | dict]) -> str:
    return "\n\n".join(f"[Chunk {i + 1}]\n{_chunk_text(chunk)}" for i, chunk in enumerate(chunks))


def stub_binary_score(query: str, answer: str, chunks: list[Chunk]) -> float:
    """Deterministic non-LLM baseline: 1.0 if answer tokens appear in chunks."""
    tokens = {t for t in re.split(r"\W+", answer.lower()) if t}
    if not tokens:
        return 0.0
    blob = "\n".join(_chunk_text(c) for c in chunks).lower()
    hits = sum(1 for t in tokens if t in blob)
    return hits / len(tokens) if tokens else 0.0


def binary_score(
    query: str,
    answer: str,
    chunks: list[Chunk | str | dict],
    *,
    llm: LLMClient | None = None,
    model: str | None = None,
    prompt_path: Path | None = None,
    max_retries: int = 3,
    use_llm: bool = False,
) -> float:
    """Return 1.0 if the passages support the proposed answer, else 0.0.

    Synchronous, single-query call.
    """
    if not use_llm or llm is None:
        return stub_binary_score(query, answer, chunks)  # type: ignore[arg-type]

    prompt_path = prompt_path or _default_prompt_path()
    system_prompt, user_template = _load_prompts(prompt_path)
    context_block = _format_chunks_block(chunks)
    user_prompt = user_template.format(query=query, answer=answer, context=context_block)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    resolved_model = model or llm.model

    last_error: Exception | None = None
    for _ in range(max_retries):
        try:
            response = llm.chat.complete(model=resolved_model, messages=messages, temperature=0.0)
            text = response.choices[0].message.content or ""
            parsed = _parse_yes_no(text)
            if parsed is not None:
                return parsed
        except Exception as exc:
            last_error = exc

    if last_error is not None:
        print(f"[llm_as_judge] binary_score failed: {last_error}")
    return 0.0


def per_chunk_hit_score(
    query: str,
    answer: str,
    chunks: list[Chunk | str | dict],
    *,
    llm: LLMClient,
    top_k: int,
    model: str | None = None,
    prompt_path: Path | None = None,
    max_retries: int = 5,
) -> float:
    """Evaluate one Q/A/chunks triple and return a fraction of relevant chunks.

    The score is ``sum(scores) / top_k`` where ``top_k`` fixes the denominator
    regardless of how many chunks were actually evaluated (unjudged chunks
    count as 0, matching the legacy semantics).
    """
    prompt_path = prompt_path or _default_prompt_path()
    system_prompt, user_template = _load_per_chunk_prompts(prompt_path)

    eval_chunks = chunks[:top_k]
    chunk_count = len(eval_chunks)
    if chunk_count == 0:
        return 0.0

    context_block = _format_chunks_block(eval_chunks)
    user_prompt = user_template.format(query=query, context=context_block, chunk_count=chunk_count)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    resolved_model = model or llm.model

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = llm.chat.complete(
                model=resolved_model,
                messages=messages,
                temperature=0.0,
                extra_body={"response_format": {"type": "json_object"}},
            )
            text = response.choices[0].message.content or ""
            scores = _parse_per_chunk_scores(text, chunk_count)
            if scores is not None:
                return sum(scores) / float(top_k)
            print(f"[llm_as_judge] Parse failure on attempt {attempt}/{max_retries}; output preview: {text[:160]!r}")
        except Exception as exc:
            last_error = exc
            print(f"[llm_as_judge] per_chunk_hit_score attempt {attempt}/{max_retries} failed: {exc}")

    if last_error is not None:
        print(f"[llm_as_judge] Giving up after {max_retries} attempts: {last_error}")
    return 0.0


def per_chunk_hit_score_batch(
    queries: list[str],
    answers: list[str],
    chunks_list: list[list[Chunk | str | dict]],
    llm: LLMClient,
    top_k: int,
    model: str | None = None,
    prompt_path: Path | None = None,
    batch_size: int | None = None,
    progress: bool = True,
) -> list[float]:
    """Sequentially grade every (query, answer, chunks) triple locally.

    ``batch_size`` is accepted for API compatibility with the previous
    implementation but is ignored -- calls are always sequential because
    the model runs locally.
    """
    del batch_size
    if not (len(queries) == len(answers) == len(chunks_list)):
        raise ValueError(
            f"Mismatch lengths: queries={len(queries)}, answers={len(answers)}, chunks={len(chunks_list)}"
        )

    total = len(queries)
    scores: list[float] = []

    for i, (q, a, chunks) in enumerate(zip(queries, answers, chunks_list)):
        score = per_chunk_hit_score(
            q, a, chunks,
            llm=llm, top_k=top_k, model=model, prompt_path=prompt_path,
        )
        scores.append(score)
        if progress:
            print(f"[llm_as_judge] {i + 1}/{total} scored={score:.3f}")

    return scores


__all__ = [
    "binary_score",
    "per_chunk_hit_score",
    "per_chunk_hit_score_batch",
    "stub_binary_score",
]
