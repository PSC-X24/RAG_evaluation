"""HyDE (Hypothetical Document Embeddings) query augmentation."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_mistralai import ChatMistralAI

from src.core.architecture.query_augmenter import QueryAugmenter

_logger = logging.getLogger(__name__)

_HYDE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "human",
        "Write a passage from a document (1024 characters) that would perfectly answer this question. "
        "Keep it brief, factual, and natural - like a real document excerpt. "
        "Do not mention sources, citations, or that this is generated. "
        "Focus on the key information that would help answer the question.\n\n"
        "Question: {question}\n\nDocument passage:",
    )
])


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
        self.model = model
        self.num_hypothetical_docs = num_hypothetical_docs

        rate_limiter = InMemoryRateLimiter(
            requests_per_second=max_calls_per_second,
            check_every_n_seconds=0.1,
            max_bucket_size=max(1.0, float(num_hypothetical_docs)),
        )
        llm = ChatMistralAI(model=model, max_retries=max_retries, rate_limiter=rate_limiter)
        self._chain = _HYDE_PROMPT | llm | StrOutputParser()

    def _generate_hypothetical_document(self, query: str) -> str:
        try:
            return self._chain.invoke({"question": query}).strip()
        except Exception as e:
            _logger.warning("HyDE generation error: %s", e)
            return ""

    def augment(self, query: str) -> list[str]:
        """Return [original_query, hyp_doc_1, ..., hyp_doc_n]."""
        with ThreadPoolExecutor(max_workers=self.num_hypothetical_docs) as pool:
            futures = [pool.submit(self._generate_hypothetical_document, query) for _ in range(self.num_hypothetical_docs)]
            docs = [f.result() for f in futures]
        return [query] + [doc for doc in docs if doc]


__all__ = ["HyDE"]
