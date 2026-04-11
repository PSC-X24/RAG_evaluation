"""Evaluate RAG outputs with an LLM-as-judge prompt.

Default :func:`binary_score` behavior is a **stub** (no LLM call). Pass
``use_llm=True`` and a real :class:`~src.components.inference.llm_client.LLMClient`
for production judging. A future root ``config.yaml`` may hold default model and
prompt paths (see CONTRIBUTING.md); until then use arguments and environment.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

from src.components.inference.llm_client import LLMClient
from src.core.models import Chunk

_PROMPT_DIR = Path(__file__).resolve().parent / "prompt"


def _default_prompt_path() -> Path:
    return _PROMPT_DIR / "en.json"


def _load_prompts(path: Path) -> tuple[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    system = str(data["system"])
    user_template = str(data["user_template"])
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
