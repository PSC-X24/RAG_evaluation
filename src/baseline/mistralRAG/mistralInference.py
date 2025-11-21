"""Inference module using Mistral chat completion.

Adapted from the legacy logic in `mistralRAG.old.py` where a prompt is
constructed from retrieved chunks and sent to the Mistral API.
"""

from __future__ import annotations

from typing import List
from mistralai import Mistral

from src.architecture.inference import Inference
from src.architecture.chunking import Chunk


class MistralInference(Inference):
    def __init__(self, api_key: str, model: str = "mistral-medium"):
        self.client = Mistral(api_key=api_key)
        self.model = model

    def _build_prompt(self, query: str, retrieved_chunks: List[Chunk]) -> str:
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
        try:
            resp = self.client.chat.complete(model=self.model, messages=messages)
            return resp.choices[0].message.content
        except Exception as e:
            return f"Error during inference: {e}"


__all__ = ["MistralInference"]
