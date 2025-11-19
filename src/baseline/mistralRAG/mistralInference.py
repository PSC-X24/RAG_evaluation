"""Inference module using Mistral chat completion.

Adapted from the legacy logic in `mistralRAG.old.py` where a prompt is
constructed from retrieved chunks and sent to the Mistral API.
"""

from __future__ import annotations

from typing import List
from mistralai import Mistral

from src.architecture.Inference import Inference
from src.architecture.Chunking import Chunk


class MistralInference(Inference):
	def __init__(self, api_key: str, model: str = "mistral-medium"):
		self.client = Mistral(api_key=api_key)
		self.model = model

	def _build_prompt(self, query: str, retrieved_chunks: List[Chunk]) -> str:
		context_sections = []
		for c in retrieved_chunks:
			meta = getattr(c, "metadata", {})
			label = meta.get("document_id")
			page = meta.get("page_number")
			header = f"[Doc {label} Page {page}]" if label else "[Chunk]"
			context_sections.append(f"{header}\n{c.get_content()}")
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
