"""Utility functions for parsing and formatting LLM responses."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.core.models import Chunk


def parse_yes_no(text: str) -> float | None:
    """Return 1.0 for YES-style, 0.0 for NO-style, or None if unclear.

    Args:
        text: Response text to parse.

    Returns:
        1.0 for YES, 0.0 for NO, None if unclear.
    """
    cleaned = text.strip().upper()
    if not cleaned:
        return None
    if re.search(r"\bYES\b", cleaned) and not re.search(r"\bNO\b", cleaned):
        return 1.0
    if re.search(r"\bNO\b", cleaned) and not re.search(r"\bYES\b", cleaned):
        return 0.0
    return None


def parse_yes_no_list(text: str, expected_count: int) -> list[float] | None:
    """Return list of 1.0/0.0 for YES/NO entries or None if invalid.

    Accepts either numbered lines ("1: YES") or a JSON array of strings.

    Args:
        text: Response text containing list of YES/NO entries.
        expected_count: Expected number of entries.

    Returns:
        List of 1.0/0.0 scores, or None if invalid.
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
            score = parse_yes_no(item)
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
        score = parse_yes_no(match.group(2))
        if score is None:
            return None
        scores.append(score)

    if expected_count != len(scores):
        return None
    return scores


def format_chunks_text(chunks: list[str]) -> str:
    """Format chunks as formatted text with indices.

    Args:
        chunks: List of text chunks.

    Returns:
        Formatted string with chunk indices and separators.
    """
    lines = [f"[CHUNK {i}]\n{chunk}" for i, chunk in enumerate(chunks, start=1)]
    return "\n\n---\n\n".join(lines)


def build_messages(system_prompt: str, user_content: str) -> list[dict[str, str]]:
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


def format_context_from_chunks(chunks: list[Chunk]) -> str:
    """Format chunks as context string.

    Args:
        chunks: List of Chunk objects.

    Returns:
        Formatted context string with chunk separators.
    """
    return "\n\n---\n\n".join(c.get_content() for c in chunks)
