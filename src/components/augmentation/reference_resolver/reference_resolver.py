"""Reference resolver for ambiguous pronouns and implicit references.

Rewrites text to replace pronouns and implicit references (he, she, it, they,
this, that, etc.) with explicit entity names so that text becomes fully
context-independent.
"""

from __future__ import annotations

import re
import time

from tqdm import tqdm

from src.components.inference.llm_client import get_llm_client
from src.utils.inference import RateLimiter


class ReferenceResolver:
    """Resolves pronouns and implicit references in text to explicit entities.

    Transforms input text so that all pronouns and implicit references
    (he, she, it, they, this, that, etc.) are replaced with the explicit
    names or noun phrases they refer to. The output is fully context-independent
    and suitable for downstream processing by entity extractors and
    proposition decomposers.

    Args:
        api_key: Deprecated, kept for backward compatibility. Ignored.
        model: Chat model name forwarded to the LLM backend.
        max_retries: Number of retry attempts on transient API errors.
        max_calls_per_second: Rate-limit for API calls.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "mistral-small-latest",
        max_retries: int = 3,
        max_calls_per_second: float = 0.5,
    ) -> None:
        self.client = get_llm_client()
        self.model = model
        self.max_retries = max_retries
        self.rate_limiter = RateLimiter(max_calls_per_second=max_calls_per_second)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_prompt_without_context(self, text: str) -> str:
        """Build the reference resolution prompt for the LLM."""
        return (
            "Your task is to rewrite the following text to resolve all pronouns and implicit references.\n"
            "Rules:\n"
            "  1. Replace every pronoun (he, she, it, they, them, I, we, etc.) with the explicit "
            "entity name or noun phrase it refers to.\n"
            "  2. Replace implicit references (this, that, these, those) with the explicit noun or noun phrase.\n"
            "  3. Preserve the original meaning and structure of the text — do not add or remove content.\n"
            "  4. Do not add explanations, comments, or preamble — output ONLY the rewritten text.\n"
            "  5. Keep the same sentence structure and flow as the original.\n\n"
            f"Text:\n{text}\n\n"
            "Rewritten text:"
        )

    def _build_prompt_with_context(self, text: str, context: str) -> str:
        """Build the reference resolution prompt including additional context."""
        return (
            "Your task is to rewrite the following text to resolve all pronouns and implicit references, "
            "using the provided context to help with resolution.\n"
            "Rules:\n"
            "  1. Replace every pronoun (he, she, it, they, them, I, we, etc.) with the explicit "
            "entity name or noun phrase it refers to.\n"
            "  2. Replace implicit references (this, that, these, those) with the explicit noun or noun phrase.\n"
            "  3. Use the provided context to help resolve ambiguous references.\n"
            "  4. Preserve the original meaning and structure of the text — do not add or remove content.\n"
            "  5. Do not add explanations, comments, or preamble — output ONLY the rewritten text.\n"
            "  6. Keep the same sentence structure and flow as the original.\n\n"
            f"Context:\n{context}\n\n"
            f"Text:\n{text}\n\n"
            "Rewritten text:"
        )

    def _call_llm_with_prompt(self, messages: list[dict], apply_rate_limit: bool = True) -> str:
        """Send messages to the LLM with exponential back-off on all errors.

        Returns the raw response text, or an empty string on failure.

        Args:
            messages: List of message dicts with role/content.
            apply_rate_limit: Apply rate limiting before the call (default True).
                Set to False when the caller already handles rate limiting.
        """
        for attempt in range(1, self.max_retries + 1):
            if apply_rate_limit:
                self.rate_limiter.wait_if_needed()
            try:
                resp = self.client.chat.complete(model=self.model, messages=messages)
                content = resp.choices[0].message.content
                return content.strip() if content else ""
            except Exception as exc:
                error_text = str(exc)
                is_rate_limited = "429" in error_text or "rate" in error_text.lower()
                print(f"ReferenceResolver error (attempt {attempt}/{self.max_retries}): {exc}")
                if attempt == self.max_retries:
                    return ""
                sleep_time = 2 ** attempt  # 2, 4, 8 … seconds
                if not is_rate_limited:
                    sleep_time = min(sleep_time * 2, 60)  # longer backoff for non-429 errors
                time.sleep(sleep_time)
        return ""

    def _call_llm(self, text: str) -> str:
        """Build prompt for reference resolution and call LLM."""
        prompt = self._build_prompt_without_context(text)
        return self._call_llm_with_prompt([{"role": "user", "content": prompt}])

    def _has_pronouns_or_references(self, text: str) -> bool:
        """Return True if text contains pronouns or implicit references.

        Lightweight regex heuristic used to skip chunks that need no resolution.
        """
        pronoun_pattern = r"\b(he|she|it|they|them|this|that|these|those|i|we|us|our|its|his|her|il|elle|ils|elles|le|lui|eux|ce|cette|ces|celui|celle|ceux|celles|je|tu|vous|nous)\b"
        return bool(re.search(pronoun_pattern, text, re.IGNORECASE))

    def _parse_batch_response(self, response: str, expected_count: int) -> tuple[list[str | None] | None, list[int]]:
        """Parse a batch LLM response into per-chunk resolved texts.

        Returns:
            (resolved_chunks, successful_indices) where resolved_chunks is a list
            of length expected_count with None for chunks that could not be parsed
            (callers should substitute originals). Returns (None, []) when fewer
            than 60 % of chunks could be parsed (signals a full retry or fallback).

        Handles output formats:
          "1. text", "[1] text", "Chunk 1: text", "1) text", …
        """
        if not response or not response.strip():
            return (None, [])

        pattern = r"(?:^|\n)(?:\s*Chunk)?\s*(?:\[)?(\d+)(?:\]|:|\.|\))?(?:\s*(?:Chunk|Text)?:)?\s*(.+?)(?=\n(?:\s*Chunk)?\s*(?:\[)?\d+|\Z)"
        matches = re.findall(pattern, response, re.DOTALL | re.MULTILINE)
        if not matches:
            return (None, [])

        matches_sorted = sorted(matches, key=lambda x: int(x[0]))

        parsed_indices: list[int] = []
        resolved: list[str] = []
        for idx_str, text in matches_sorted:
            parsed_indices.append(int(idx_str) - 1)  # 0-based
            resolved.append(text.strip())

        success_rate = len(resolved) / expected_count
        if success_rate < 0.60:
            return (None, [])

        # Build a full-length list; missing entries stay None (caller uses original)
        full_result: list[str | None] = [None] * expected_count
        for idx, text in zip(parsed_indices, resolved):
            if idx < expected_count:
                full_result[idx] = text

        return (full_result, list(range(expected_count)))

    def _build_batch_prompt(
        self,
        texts: list[str],
        contexts: list[str | None] | None = None,
    ) -> str:
        """Build a numbered batch prompt for resolving multiple chunks at once."""
        batch_prompt = (
            "Your task is to resolve pronouns and implicit references in each of the following chunks.\n"
            "For each chunk, output ONLY the resolved text, numbered sequentially.\n"
            "Rules:\n"
            "  1. Replace every pronoun (he, she, it, they, them, I, we, etc.) with the explicit entity or noun phrase.\n"
            "  2. Replace implicit references (this, that, these, those) with the explicit noun or noun phrase.\n"
            "  3. Preserve original meaning and structure — do not add or remove content.\n"
            "  4. Output ONLY the resolved text for each chunk, no explanations.\n"
            "  5. Keep the same sentence structure and flow as the original.\n\n"
        )

        if contexts is None:
            contexts = [None] * len(texts)

        for i, (text, context) in enumerate(zip(texts, contexts), 1):
            batch_prompt += f"[Chunk {i}]\n"
            if context and self._has_pronouns_or_references(text):
                batch_prompt += f"Context: {context}\n\n"
            batch_prompt += f"Text: {text}\n\n"

        batch_prompt += "Resolved chunks (numbered 1, 2, 3, ...):\n"
        return batch_prompt

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve_references(self, text: str, context: str = None) -> str:
        """Resolve pronouns and implicit references in a single text.

        On error, returns the original text unchanged.

        Args:
            text: Input text to resolve.
            context: Optional surrounding context to aid resolution.

        Returns:
            Resolved text, or the original if resolution fails.
        """
        print("Resolving references in text {" + text[:50] + ("..." if len(text) > 50 else "") + "}")
        if not text or not text.strip():
            return text

        if context:
            prompt = self._build_prompt_with_context(text, context)
        else:
            prompt = self._build_prompt_without_context(text)

        resolved_text = self._call_llm_with_prompt([{"role": "user", "content": prompt}])
        if not resolved_text:
            print("Reference resolution failed, returning original text.")
            return text

        return resolved_text

    def resolve_references_batch(
        self,
        texts: list[str],
        contexts: list[str | None] | None = None,
        batch_size: int = 5,
        use_parallel: bool = False,
        max_workers: int = 3,
    ) -> list[str]:
        """Resolve pronouns and references in multiple chunks via batched LLM calls.

        Each batch is attempted once. On any failure the original texts are kept
        for that batch and processing continues. After 3 consecutive failures the
        remaining batches are skipped (circuit breaker).

        Chunks that contain no pronouns or implicit references are never sent to
        the API, saving API calls for numeric tables, citation lists, etc.

        Args:
            texts: List of text chunks to resolve.
            contexts: Context strings parallel to texts (None per chunk = no context).
            batch_size: Chunks per LLM call (default 5).
            use_parallel: Kept for API compatibility; currently ignored.
            max_workers: Kept for API compatibility; currently ignored.

        Returns:
            List of resolved texts, same length and order as input.
            Chunks that failed resolution are returned unchanged.
        """
        if not texts:
            return []

        if contexts is None:
            contexts = [None] * len(texts)
        elif len(contexts) != len(texts):
            raise ValueError(f"contexts length ({len(contexts)}) must match texts length ({len(texts)})")
        contexts = [c if c and c.strip() else None for c in contexts]

        # Start with originals; overwrite where resolution succeeds.
        result = list(texts)

        # Skip chunks that contain no pronouns / implicit references.
        resolve_indices = [i for i, t in enumerate(texts) if self._has_pronouns_or_references(t)]
        if not resolve_indices:
            return result

        texts_to_resolve = [texts[i] for i in resolve_indices]
        contexts_to_resolve = [contexts[i] for i in resolve_indices]

        n = len(texts_to_resolve)
        n_batches = (n + batch_size - 1) // batch_size

        consecutive_failures = 0
        with tqdm(total=n_batches, desc="Resolving chunks", unit="batch") as pbar:
            for batch_start in range(0, n, batch_size):
                batch_end = min(batch_start + batch_size, n)
                batch_texts = texts_to_resolve[batch_start:batch_end]
                batch_ctx = contexts_to_resolve[batch_start:batch_end]

                if consecutive_failures >= 3:
                    pbar.set_postfix_str("circuit breaker open — skipping remaining batches")
                    pbar.update(n_batches - pbar.n)
                    break

                self.rate_limiter.wait_if_needed()

                # Single attempt per batch — no outer retry loop.
                # The Azure client already retries 3× internally; a timed-out or
                # 503'd batch will not improve on retry with the same large prompt.
                prompt = self._build_batch_prompt(batch_texts, batch_ctx)
                response = ""
                try:
                    resp = self.client.chat.complete(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    content = resp.choices[0].message.content
                    response = content.strip() if content else ""
                except Exception as exc:
                    pbar.write(f"ReferenceResolver batch error: {exc}")

                resolved_batch, _ = self._parse_batch_response(response, len(batch_texts))

                if resolved_batch is None:
                    consecutive_failures += 1
                    pbar.set_postfix(failures=consecutive_failures)
                else:
                    consecutive_failures = 0
                    for j, resolved_text in enumerate(resolved_batch):
                        original_idx = resolve_indices[batch_start + j]
                        result[original_idx] = resolved_text if resolved_text is not None else texts[original_idx]

                pbar.update(1)

        return result
