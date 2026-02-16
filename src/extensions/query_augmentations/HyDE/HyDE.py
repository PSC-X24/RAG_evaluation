"""HyDE (Hypothetical Document Embeddings) query augmentation.

Implements HyDE query augmentation by generating hypothetical documents
that could answer the user's query, then using these as additional
retrieval queries. Adapted from MistralRAG inference patterns.
"""

from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from mistralai import Mistral

from src.architecture.QueryAugmenter import QueryAugmenter
from src.classes import RateLimiter

load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")
if not api_key:
    raise ValueError(
        "MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file."
    )


class HyDE(QueryAugmenter):
    """HyDE query augmenter using Mistral LLM to generate hypothetical documents.

    Generates one or more hypothetical document passages that could answer
    the user's query, then returns these as augmented queries for retrieval.
    The generated passages are embedded and searched, potentially improving
    retrieval by bridging the semantic gap between questions and answers.
    """

    def __init__(
        self,
        api_key: str = api_key,
        model: str = "mistral-small-latest",
        max_retries: int = 3,
        max_calls_per_second: float = 0.5,
        num_hypothetical_docs: int = 1,
    ):
        """Initialize HyDE augmenter.

        Args:
            api_key: Mistral API key (defaults to MISTRAL_API_KEY env var).
            model: Mistral model to use for generation (small models recommended for speed/cost).
            max_retries: Maximum number of retry attempts for API calls.
            max_calls_per_second: Rate limit for API calls.
            num_hypothetical_docs: Number of hypothetical documents to generate per query.

        """
        if not api_key:
            raise ValueError(
                "MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file."
            )
        self.client = Mistral(api_key=api_key)
        self.model = model
        self.max_retries = max_retries
        self.rate_limiter = RateLimiter(max_calls_per_second=max_calls_per_second)
        self.num_hypothetical_docs = num_hypothetical_docs

    def _build_hyde_prompt(self, query: str) -> str:
        """Build prompt for generating a hypothetical document.

        The prompt instructs the model to generate a concise passage that would
        answer the question, written as if it came from a document chunk.
        """
        return (
            "Write a concise passage from a document that would perfectly answer this question. "
            "Keep it brief, factual, and natural - like a real document excerpt. "
            "Do not mention sources, citations, or that this is generated. "
            "Focus on the key information that would help answer the question.\n\n"
            f"Question: {query}\n\n"
            "Document passage:"
        )

    def _generate_hypothetical_document(self, query: str) -> str:
        """Generate a single hypothetical document for the query.

        Args:
            query: The user's query.

        Returns:
            Generated hypothetical document text, or empty string on failure.

        """
        prompt = self._build_hyde_prompt(query)
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]

        for attempt in range(1, self.max_retries + 1):
            self.rate_limiter.wait_if_needed()
            try:
                resp = self.client.chat.complete(model=self.model, messages=messages)  # type: ignore
                content = resp.choices[0].message.content
                return content.strip() if content and isinstance(content, str) else ""
            except Exception as e:
                error_text = str(e)
                is_rate_limited = "429" in error_text or "rate" in error_text.lower()
                if is_rate_limited and attempt < self.max_retries:
                    backoff_seconds = 2 ** (attempt - 1)
                    time.sleep(backoff_seconds)
                    continue
                # Log error but don't crash
                print(
                    f"HyDE generation error (attempt {attempt}/{self.max_retries}): {e}"
                )
                if attempt == self.max_retries:
                    return ""
        return ""

    def augment(self, query: str) -> list[str]:  # type: ignore[override]
        """Augment query using HyDE method.

        Generates hypothetical documents that could answer the query,
        then returns these as additional retrieval queries alongside
        the original query.

        Args:
            query: The original user query.

        Returns:
            List of query strings: [original_query, hypothetical_doc1, hypothetical_doc2, ...]
            If generation fails, returns just [original_query].

        """
        augmented_queries = [query]  # Always include original query first

        for i in range(self.num_hypothetical_docs):
            hyde_doc = self._generate_hypothetical_document(query)
            if hyde_doc and hyde_doc.strip():
                augmented_queries.append(hyde_doc)

        return augmented_queries

    # TODO Add averaging of multiple augmented documents embeddings (1. Normalize all embeddings 2. Average them) But it requires to accept embeddings instead of the query


__all__ = ["HyDE"]
