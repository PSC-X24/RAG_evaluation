"""Inference module using Mistral chat completion.

Adapted from the legacy logic in `mistralRAG.old.py` where a prompt is
constructed from retrieved chunks and sent to the Mistral API.
"""

from __future__ import annotations

import time

from src.components.inference.llm_client import get_llm_client
from src.core.architecture.chunking import Chunk
from src.core.architecture.inference import Inference
from src.utils.inference import RateLimiter


class MistralInference(Inference):
    """Define Mistral-based inference: constructs prompts from retrieved chunks and queries Mistral API."""

    def __init__(
        self,
        model: str = "mistral-medium",
        max_retries: int = 3,
        max_calls_per_second: float = 0.5,
    ):
        self.client = get_llm_client()
        self.model = model
        self.max_retries = max_retries
        self.rate_limiter = RateLimiter(max_calls_per_second=max_calls_per_second)

    def _build_prompt(self, query: str, retrieved_chunks: list[Chunk]) -> str:
        context_sections = []
        for c in retrieved_chunks:
            # Skip chunks with no content
            content = c.get_content()
            if not content or not content.strip():
                continue

            # Use direct attributes first, fallback to metadata
            document_id = getattr(c, "document_id", None)
            meta = getattr(c, "metadata", {})
            page = meta.get("page_number")

            # If page_span is available, use first page
            if not page and hasattr(c, "page_span") and c.page_span:
                page = c.page_span[0]

            if document_id and page:
                header = f"[Doc {document_id} Page {page}]"
            elif document_id:
                header = f"[Doc {document_id}]"
            else:
                header = "[Chunk]"

            context_sections.append(f"{header}\n{content}")

        joined = "\n\n".join(context_sections) if context_sections else "(No context)"
        return (
            "You are a helpful assistant. Use ONLY the provided context to answer.\n"
            "If the answer is not contained, say you don't know.\n\n"
            f"Context:\n---------------------\n{joined}\n---------------------\n"
            f"Query: {query}\nAnswer:"
        )

    def infer_from_chunks(self, query: str, retrieved_chunks: list[Chunk]) -> str:  # type: ignore[override]
        prompt = self._build_prompt(query, retrieved_chunks)
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(1, self.max_retries + 1):
            self.rate_limiter.wait_if_needed()
            try:
                resp = self.client.chat.complete(model=self.model, messages=messages)  # type: ignore
                return str(resp.choices[0].message.content)
            except Exception as e:
                error_text = str(e)
                is_rate_limited = "429" in error_text or "rate" in error_text.lower()
                if is_rate_limited and attempt < self.max_retries:
                    backoff_seconds = 2 ** (attempt - 1)
                    time.sleep(backoff_seconds)
                    continue
                return f"Error during inference: {e}"


__all__ = ["MistralInference"]
