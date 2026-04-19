"""Dataset mappers for standardizing different dataset formats.

Provides functions to map various dataset item formats (ViDoRe V3, HotpotQA, etc.)
to a common evaluation schema with keys: query, answer, context, expected_answer.
"""

from typing import Any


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


def map_hotpotqa(item: dict[str, Any]) -> dict[str, Any]:
    """Map HotpotQA dataset item to evaluation schema.

    Args:
        item: HotpotQA dev split item with fields: question, answer, supporting_facts.
              supporting_facts format: list[list[list[str]]] where each element is a group
              of facts, and each fact is [article_name, fact_text].

    Returns:
        Mapped dict with keys: query, answer, context, expected_answer.
    """
    return {
        "query": item.get("question", ""),
        "answer": item.get("answer", ""),
        "context": "\n".join(
            [fact[0] for group in item.get("supporting_facts", []) for fact in group]
        ),
        "expected_answer": item.get("answer", ""),
    }
