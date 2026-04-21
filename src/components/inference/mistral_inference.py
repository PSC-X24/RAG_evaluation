"""Inference module using the local OpenAI-compatible LLM.

Given a user query and the chunks retrieved by the RAG pipeline, builds a
prompt and queries the local chat-completions server.
"""

from __future__ import annotations

import time

from src.components.inference.llm_client import get_llm_client
from src.core.architecture.chunking import Chunk
from src.core.architecture.inference import Inference


class LocalLLMInference(Inference):
    """Build prompts from retrieved chunks and query the local LLM server."""

    def __init__(
        self,
        model: str | None = None,
        max_retries: int = 3,
    ):
        self.client = get_llm_client()
        self.model = model or self.client.model
        self.max_retries = max_retries

    def _build_prompt(self, query: str, retrieved_chunks: list[Chunk]) -> str:
        context_sections = []
        for c in retrieved_chunks:
            content = c.get_content()
            if not content or not content.strip():
                continue

            document_id = getattr(c, "document_id", None)
            meta = getattr(c, "metadata", {})
            page = meta.get("page_number")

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
            try:
                resp = self.client.chat.complete(model=self.model, messages=messages)
                return str(resp.choices[0].message.content)
            except Exception as e:
                if attempt < self.max_retries:
                    time.sleep(0.5)
                    continue
                return f"Error during inference: {e}"
        return ""


__all__ = ["LocalLLMInference"]
