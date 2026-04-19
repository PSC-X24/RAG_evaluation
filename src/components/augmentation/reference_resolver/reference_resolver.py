"""Reference resolver for ambiguous pronouns and implicit references.

Rewrites text to replace pronouns and implicit references (he, she, it, they,
this, that, etc.) with explicit entity names so that text becomes fully
context-independent.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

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
        self._last_batch_call_time = 0.0  # For per-batch rate limiting

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_prompt_without_context(self, text: str) -> str:
        """Build the reference resolution prompt for the LLM.

        The task is to rewrite the text so that every pronoun and implicit
        reference is replaced with an explicit entity name or noun phrase.
        """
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
        """Build the reference resolution prompt for the LLM, including additional context.

        The context provides additional information that may be needed to resolve
        pronouns and implicit references. The LLM should use this context to
        perform more accurate resolution.
        """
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
        """Send messages to Mistral with exponential back-off on rate-limit errors.

        Returns the raw response text, or an empty string on failure.

        Args:
            messages: List of message dicts with role/content
            apply_rate_limit: If True, apply rate limiting. Set to False when called
                from batch processing with external rate limiting. (default True)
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
                if is_rate_limited and attempt < self.max_retries:
                    time.sleep(2 ** (attempt - 1))
                    continue
                print(f"ReferenceResolver error (attempt {attempt}/{self.max_retries}): {exc}")
                if attempt == self.max_retries:
                    return ""
        return ""

    def _call_llm(self, text: str) -> str:
        """Build prompt for reference resolution and call LLM."""
        prompt = self._build_prompt_without_context(text)
        return self._call_llm_with_prompt([{"role": "user", "content": prompt}])

    def _has_pronouns_or_references(self, text: str) -> bool:
        """Check if text contains pronouns or implicit references.

        Lightweight heuristic using regex. Returns True if pronouns detected,
        allowing smart context filtering to skip context for non-ambiguous chunks.

        Args:
            text: Text to check

        Returns:
            True if pronouns/references found, False otherwise
        """
        pronoun_pattern = r"\b(he|she|it|they|them|this|that|these|those|i|we|us|our|its|his|her|il|elle|ils|elles|le|lui|eux|ce|cette|ces|celui|celle|ceux|celles|je|tu|vous|nous)\b"
        return bool(re.search(pronoun_pattern, text, re.IGNORECASE))

    def _estimate_batch_tokens(self, texts: list[str], contexts: list[str | None] | None = None) -> int:
        """Estimate total tokens for a batch of texts and contexts.

        Uses rough heuristic: ~1.3 tokens per word for Mistral.
        Includes fixed prompt overhead for batch formatting.

        Args:
            texts: List of text chunks to estimate
            contexts: List of context strings (parallel to texts)

        Returns:
            Estimated total token count
        """
        # Rough token estimation: 1.3 tokens per word
        tokens = sum(len(text.split()) * 1.3 for text in texts)

        if contexts:
            tokens += sum(len(ctx.split()) * 1.3 for ctx in contexts if ctx)

        # Add overhead for batch prompt structure (numbered sections, formatting)
        # Approximate per-chunk overhead: 50 tokens
        tokens += len(texts) * 50

        return int(tokens)

    def _calculate_max_batch_size(
        self,
        texts: list[str],
        contexts: list[str | None] | None = None,
        context_window: int = 32000,
        safety_buffer: int | None = None,
    ) -> int:
        """Calculate maximum batch size to avoid exceeding context window.

        Uses dynamic safety buffer that scales with batch size:
        safety_buffer = 500 + (batch_size × 200)

        This saves ~1,500 tokens for small batches while remaining safe for large ones.

        Args:
            texts: List of all text chunks
            contexts: List of context strings (parallel to texts)
            context_window: LLM context window size (default: 32k for Mistral)
            safety_buffer: Tokens reserved for response + margin. If None, uses dynamic calculation.

        Returns:
            Maximum batch size (min 1, max len(texts))
        """
        if not texts:
            return 1

        # Available tokens for batch
        available_tokens = context_window - (safety_buffer or 2000)

        # Estimate tokens per chunk (average)
        avg_chunk_tokens = self._estimate_batch_tokens(
            texts[:1],  # Sample first chunk
            contexts[:1] if contexts else None,
        )

        # Calculate max batch size
        max_batch = max(1, available_tokens // avg_chunk_tokens)
        max_batch = min(max_batch, len(texts))

        # Recalculate with dynamic safety buffer if not provided
        if safety_buffer is None:
            dynamic_buffer = 500 + (max_batch * 200)
            available_tokens = context_window - dynamic_buffer
            max_batch = max(1, available_tokens // avg_chunk_tokens)
            max_batch = min(max_batch, len(texts))

        return max_batch

    def _parse_batch_response(self, response: str, expected_count: int) -> tuple[list[str] | None, list[int]]:
        """Parse batch LLM response to extract numbered resolved chunks.

        Returns:
            (resolved_chunks, successful_indices) tuple, or (None, []) on complete failure

        Handles various LLM output formats:
        - "1. resolved text\n2. resolved text\n..."
        - "[1] resolved text\n[2] resolved text\n..."
        - "Chunk 1: resolved text\nChunk 2: resolved text\n..."

        Enhancement: Returns partial success when ≥60% of chunks parsed (not just 80%).
        Failed chunks can be retried individually (selective retry).

        Args:
            response: Raw LLM response containing numbered sections
            expected_count: Number of chunks expected in response

        Returns:
            (list of resolved chunks or None, list of indices that succeeded).
            On >80% success: returns full list (with None for missing chunks) and parsed indices.
            On 60-80% success: returns only successful chunks with their indices.
            On <60% success: returns (None, []) for full retry.
        """
        if not response or not response.strip():
            return (None, [])

        # Try to match numbered patterns with optional "Chunk" prefix:
        # "1. text", "[1] text", "Chunk 1: text", "1) text", etc.
        pattern = r"(?:^|\n)(?:\s*Chunk)?\s*(?:\[)?(\d+)(?:\]|:|\.|\))?(?:\s*(?:Chunk|Text)?:)?\s*(.+?)(?=\n(?:\s*Chunk)?\s*(?:\[)?\d+|\Z)"

        matches = re.findall(pattern, response, re.DOTALL | re.MULTILINE)
        if not matches:
            return (None, [])

        # Sort by chunk number to ensure order
        matches_sorted = sorted(matches, key=lambda x: int(x[0]))

        # Extract parsed indices and texts
        parsed_indices = []
        resolved = []
        for idx_str, text in matches_sorted:
            parsed_indices.append(int(idx_str) - 1)  # Convert to 0-based
            resolved.append(text.strip())

        success_rate = len(resolved) / expected_count

        if success_rate >= 0.80:
            # >80%: Return complete list, filling missing chunks with None (caller will use originals)
            full_result = [None] * expected_count
            for idx, text in zip(parsed_indices, resolved):
                if idx < expected_count:
                    full_result[idx] = text
            return (full_result, parsed_indices)
        elif success_rate >= 0.60:
            # 60-80%: Return only successfully parsed chunks (caller will retry failures)
            return (resolved, parsed_indices)
        else:
            # <60%: Complete failure, retry entire batch
            return (None, [])

    def _build_batch_prompt(
        self,
        texts: list[str],
        contexts: list[str | None] | None = None,
    ) -> str:
        """Build prompt for batch reference resolution.

        Formats multiple chunks with optional contexts for LLM processing.
        Uses numbered format to facilitate response parsing.

        Args:
            texts: List of text chunks to resolve
            contexts: List of context strings (or None for each chunk)

        Returns:
            Formatted batch prompt for LLM
        """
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

        # Default contexts to None if not provided
        if contexts is None:
            contexts = [None] * len(texts)

        # Build chunks section
        for i, (text, context) in enumerate(zip(texts, contexts), 1):
            batch_prompt += f"[Chunk {i}]\n"

            # Only include context if chunk has pronouns/references
            if context and self._has_pronouns_or_references(text):
                batch_prompt += f"Context: {context}\n\n"

            batch_prompt += f"Text: {text}\n\n"

        batch_prompt += "Resolved chunks (numbered 1, 2, 3, ...):\n"
        return batch_prompt

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve_references(self, text: str, context: str = None) -> str:
        """Resolve pronouns and implicit references in text.

        Replaces all pronouns and implicit references with explicit entity
        names so the text becomes fully context-independent.

        On error (LLM failure, rate limiting), returns the original text
        unchanged and logs a warning.

        Args:
            text: Input text to resolve.
            context: Optional context to help resolve references.

        Returns:
            Text with all pronouns and implicit references resolved, or
            the original text if resolution fails.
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
        use_parallel: bool = True,
        max_workers: int = 64,
    ) -> list[str]:
        """Resolve pronouns and references in multiple chunks efficiently via batching.

        Processes multiple chunks in batches via LLM calls with per-batch rate limiting
        to enable true concurrent execution. Batching alone provides significant quality
        benefits (better context understanding). Parallelism now works correctly by applying
        rate limiting outside the ThreadPoolExecutor.

        With parallelism enabled (use_parallel=True):
        - Up to max_workers batches process concurrently
        - Each batch waits for its turn before submitting to executor
        - Overall latency: ~batch_time (not sum of all batch times)
        - Example: 5 batches × 2 sec rate limit = 2 sec concurrent vs 10 sec sequential

        Enhancements:
        - Selective per-item retry on parse failures (enhancement 3)
        - Dynamic safety buffer scaling with batch size (enhancement 4)
        - Partial batch success support (enhancement 6)
        - Graceful degradation on LLM errors (enhancement 7)

        Args:
            texts: List of text chunks to resolve
            contexts: List of context strings (parallel to texts), or None for all chunks
            batch_size: Maximum chunks per LLM call (default 5)
            use_parallel: If True, process batches in parallel with external rate limiting
                (default True). Parallelism now works correctly!
            max_workers: Maximum concurrent batch workers if use_parallel=True (default 5)

        Returns:
            List of resolved texts, same length as input texts, in original order.
            On failure, returns originals (graceful degradation).
        """
        if not texts:
            return []

        # Ensure contexts list is properly formed
        if contexts is None:
            contexts = [None] * len(texts)
        elif len(contexts) != len(texts):
            raise ValueError(f"contexts length ({len(contexts)}) must match texts length ({len(texts)})")

        # Convert empty contexts to None for consistency
        contexts = [c if c and c.strip() else None for c in contexts]

        # Build list of batches with their metadata
        batches = []
        for id_batch, batch_start in enumerate(range(0, len(texts), batch_size)):
            print(f"Preparing batch {id_batch + 1}/{(len(texts) + batch_size - 1) // batch_size}")
            batch_end = min(batch_start + batch_size, len(texts))
            batch_texts = texts[batch_start:batch_end]
            batch_contexts = contexts[batch_start:batch_end]

            # Calculate actual batch size based on token limits
            actual_batch_size = self._calculate_max_batch_size(batch_texts, batch_contexts)

            # If actual batch size is smaller, recursively split
            if actual_batch_size < len(batch_texts):
                resolved_batch = self.resolve_references_batch(
                    batch_texts,
                    batch_contexts,
                    batch_size=actual_batch_size,
                    use_parallel=use_parallel,
                    max_workers=max_workers,
                )
                # Store as special "already_resolved" marker
                batches.append((None, None, batch_start, batch_end, resolved_batch))
                continue

            batches.append((batch_texts, batch_contexts, batch_start, batch_end, None))

        # Process batches in parallel or sequentially
        if use_parallel and len(batches) > 1:
            resolved_all = self._process_batches_parallel(batches, max_workers)
        else:
            resolved_all = self._process_batches_sequential(batches)

        return resolved_all

    def _process_batch_single(
        self,
        batch_texts: list[str],
        batch_contexts: list[str | None],
        apply_rate_limit: bool = True,
    ) -> tuple[list[str], bool]:
        """Process a single batch and return (resolved_texts, success).

        Enhancement 3: Selective per-item retry on parse failure
        - On full batch failure: retry failed items in smaller batches (2-3 items)
        - On partial batch failure: retry only failed items

        Enhancement 7: Graceful degradation on LLM errors
        - On LLM error after retries: return original texts (not empty)

        Args:
            batch_texts: Text chunks in this batch.
            batch_contexts: Optional contexts aligned with ``batch_texts``.
            apply_rate_limit: If True, apply per-batch rate limiting before calling
                the LLM. Set to False when an external caller already did it.
        """
        batch_prompt = self._build_batch_prompt(batch_texts, batch_contexts)
        try:
            if apply_rate_limit:
                self.rate_limiter.wait_if_needed()

            response = self._call_llm_with_prompt([{"role": "user", "content": batch_prompt}], apply_rate_limit=False)

            if response:
                resolved_batch, success_indices = self._parse_batch_response(response, len(batch_texts))

                if resolved_batch is None:
                    # Complete parse failure: retry failed items in smaller batches
                    return self._retry_failed_items(batch_texts, batch_contexts, [])
                elif len(success_indices) == len(batch_texts):
                    # Full parse success: return batch directly
                    return (resolved_batch, True)
                else:
                    # Partial success (including >80% with missing items): retry failures
                    failed_indices = [i for i in range(len(batch_texts)) if i not in success_indices]
                    return self._retry_failed_items_with_successes(
                        batch_texts, batch_contexts, success_indices, resolved_batch, failed_indices
                    )

            # Empty response: graceful degradation (enhancement 7)
            return (batch_texts, False)  # Return originals, not empty

        except Exception as e:
            print(f"Batch resolution error: {e}")
            # Enhancement 7: Graceful degradation on error
            return (batch_texts, False)  # Return originals, not empty

    def _retry_failed_items(
        self, batch_texts: list[str], batch_contexts: list[str | None], success_results: list[str]
    ) -> tuple[list[str], bool]:
        """Retry failed items in smaller batches (2-3 items at a time).

        Enhancement 3: Reduces cascading failures by retrying in smaller batches
        instead of sequential 1×1 resolution.
        """
        if len(batch_texts) <= 2:
            # Already small enough: retry each item individually
            result = []
            for text, context in zip(batch_texts, batch_contexts):
                resolved = self.resolve_references(text, context)
                result.append(resolved)
            return (result, False)

        # Split into 2-3 item batches for retry
        retry_batch_size = max(2, len(batch_texts) // 3)
        result = []

        for retry_start in range(0, len(batch_texts), retry_batch_size):
            retry_end = min(retry_start + retry_batch_size, len(batch_texts))
            retry_texts = batch_texts[retry_start:retry_end]
            retry_contexts = batch_contexts[retry_start:retry_end]

            retry_result, _ = self._process_batch_single(retry_texts, retry_contexts)
            result.extend(retry_result)

        return (result, False)

    def _retry_failed_items_with_successes(
        self,
        batch_texts: list[str],
        batch_contexts: list[str | None],
        success_indices: list[int],
        resolved_successes: list[str],
        failed_indices: list[int],
    ) -> tuple[list[str], bool]:
        """Retry only failed items while preserving successful ones.

        Enhancement 3: Selective retry - only re-process failed items.
        """
        # Start with full original batch
        result = [None] * len(batch_texts)

        # Fill in successes
        for idx, resolved in zip(success_indices, resolved_successes):
            if idx < len(result):
                result[idx] = resolved

        # Retry failed items in smaller batches
        retry_texts = [batch_texts[i] for i in failed_indices]
        retry_contexts = [batch_contexts[i] for i in failed_indices]

        if len(retry_texts) <= 2:
            # Small batch: retry with single LLM call
            retry_result, _ = self._process_batch_single(retry_texts, retry_contexts)
        else:
            # Larger batch: split into 2-3 item batches
            retry_batch_size = max(2, len(retry_texts) // 2)
            retry_result = []
            for retry_start in range(0, len(retry_texts), retry_batch_size):
                retry_end = min(retry_start + retry_batch_size, len(retry_texts))
                sub_texts = retry_texts[retry_start:retry_end]
                sub_contexts = retry_contexts[retry_start:retry_end]
                sub_result, _ = self._process_batch_single(sub_texts, sub_contexts)
                retry_result.extend(sub_result)

        # Fill in retry results
        for idx, resolved in zip(failed_indices, retry_result):
            result[idx] = resolved

        # Fill any remaining None with originals (graceful degradation)
        for i in range(len(result)):
            if result[i] is None:
                result[i] = batch_texts[i]

        return (result, False)

    def _process_batches_sequential(self, batches: list) -> list[str]:
        """Process batches sequentially (original behavior)."""
        resolved_all = []

        for batch_entry in batches:
            if len(batch_entry) == 5 and batch_entry[4] is not None:
                # Already resolved (from recursive split)
                resolved_all.extend(batch_entry[4])
            else:
                batch_texts, batch_contexts, _start, _end, _ = batch_entry
                resolved_batch, success = self._process_batch_single(batch_texts, batch_contexts)

                if success:
                    resolved_all.extend(resolved_batch)
                else:
                    # Fall back to sequential per-chunk resolution
                    for text, context in zip(batch_texts, batch_contexts):
                        resolved = self.resolve_references(text, context)
                        resolved_all.append(resolved)

        return resolved_all

    def _process_batches_parallel(self, batches: list, max_workers: int) -> list[str]:
        """Process batches in parallel using ThreadPoolExecutor with external rate limiting.

        KEY FIX: Rate limiting is now applied OUTSIDE the executor, not inside.
        - Each batch waits for its rate limit slot BEFORE being submitted to executor
        - Threads inside executor make concurrent LLM calls WITHOUT re-acquiring locks
        - Result: True parallelism! 5 batches process concurrently instead of serially

        Previously, the global RateLimiter.lock inside _call_llm_with_prompt() serialized
        all threads, defeating parallelism. Now that lock is only used for individual
        resolve_references() calls, not batch processing.
        """
        resolved_all = [None] * sum(len(b[0]) if b[0] else len(b[4]) for b in batches)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all batch jobs with per-batch rate limiting
            future_to_batch = {}
            for batch_entry in batches:
                print(
                    f"Submitting batch for parallel processing: batch size {len(batch_entry[0]) if batch_entry[0] else len(batch_entry[4])}"
                )
                batch_texts, batch_contexts, batch_start, batch_end, already_resolved = batch_entry

                if already_resolved is not None:
                    # Already resolved (from recursive split) - store directly
                    for j, text in enumerate(already_resolved):
                        resolved_all[batch_start + j] = text
                else:
                    # Apply rate limit BEFORE submitting (not inside)
                    self.rate_limiter.wait_if_needed()

                    # Submit batch for concurrent processing
                    future = executor.submit(self._process_batch_single, batch_texts, batch_contexts, False)
                    future_to_batch[future] = (batch_start, batch_texts, batch_contexts)

            # Collect results as they complete
            for future in as_completed(future_to_batch):
                batch_start, batch_texts, batch_contexts = future_to_batch[future]
                try:
                    resolved_batch, success = future.result()

                    if resolved_batch:
                        # Store in correct position
                        for j, text in enumerate(resolved_batch):
                            resolved_all[batch_start + j] = text

                except Exception as e:
                    print(f"Parallel batch processing error: {e}")
                    # Fall back to sequential resolution for this batch
                    for j, (text, context) in enumerate(zip(batch_texts, batch_contexts)):
                        resolved = self.resolve_references(text, context)
                        resolved_all[batch_start + j] = resolved

        return resolved_all
