"""HyDE (Hypothetical Document Embeddings) query augmentation."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from langchain_mistralai import ChatMistralAI

from src.core.architecture.query_augmenter import QueryAugmenter
from src.utils.inference import RateLimiter

_logger = logging.getLogger(__name__)


class HyDE(QueryAugmenter):
    """HyDE query augmenter — generates hypothetical document passages via LLM."""

    def __init__(
        self,
        api_key: str | None = None,  # deprecated no-op, kept for backward compat
        model: str = "mistral-small-latest",
        max_retries: int = 3,
        max_calls_per_second: float = 0.5,
        num_hypothetical_docs: int = 1,
    ):
        _ = api_key
        self._chain = ChatMistralAI(model=model, max_retries=max_retries)
        self.model = model
        self.max_retries = max_retries
        self.rate_limiter = RateLimiter(max_calls_per_second=max_calls_per_second)
        self.num_hypothetical_docs = num_hypothetical_docs

    @staticmethod
    def _build_prompt(query: str) -> str:
        return (
            "Write a passage from a document (1024 characters) that would perfectly answer this question. "
            "Keep it brief, factual, and natural - like a real document excerpt. "
            "Do not mention sources, citations, or that this is generated. "
            "Focus on the key information that would help answer the question.\n\n"
            f"Question: {query}\n\nDocument passage:"
        )

    def _generate_hypothetical_document(self, query: str) -> str:
        try:
            prompt = self._build_prompt(query)
            result = self._chain.invoke(prompt)
            text = result.content if hasattr(result, "content") else str(result)
            return text.strip() if text else ""
        except Exception as exc:
            _logger.warning("HyDE generation error: %s", exc)
            return ""

    def augment(self, query: str) -> list[str]:
        """Return [original_query, hyp_doc_1, ..., hyp_doc_n]."""
        if self.num_hypothetical_docs <= 1:
            docs = [self._generate_hypothetical_document(query)]
        else:
            with ThreadPoolExecutor(max_workers=self.num_hypothetical_docs) as pool:
                futures = [
                    pool.submit(self._generate_hypothetical_document, query) for _ in range(self.num_hypothetical_docs)
                ]
                docs = [f.result() for f in futures]
        return [query] + [doc for doc in docs if doc]


__all__ = ["HyDE"]
