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

    def _call_llm_with_prompt(self, messages: list[dict]) -> str:
        """Send messages to Mistral with exponential back-off on rate-limit errors.

        Returns the raw response text, or an empty string on failure.
        """
        for attempt in range(1, self.max_retries + 1):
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
        safety_buffer: int = 2000,
    ) -> int:
        """Calculate maximum batch size to avoid exceeding context window.

        Splits batch if necessary to keep within token limits.

        Args:
            texts: List of all text chunks
            contexts: List of context strings (parallel to texts)
            context_window: LLM context window size (default: 32k for Mistral)
            safety_buffer: Tokens reserved for response + margin

        Returns:
            Maximum batch size (min 1, max len(texts))
        """
        if not texts:
            return 1

        # Available tokens for batch
        available_tokens = context_window - safety_buffer

        # Estimate tokens per chunk (average)
        avg_chunk_tokens = self._estimate_batch_tokens(
            texts[:1],  # Sample first chunk
            contexts[:1] if contexts else None,
        )

        # Calculate max batch size
        max_batch = max(1, available_tokens // avg_chunk_tokens)
        return min(max_batch, len(texts))

    def _parse_batch_response(self, response: str, expected_count: int) -> list[str]:
        """Parse batch LLM response to extract numbered resolved chunks.

        Handles various LLM output formats:
        - "1. resolved text\n2. resolved text\n..."
        - "[1] resolved text\n[2] resolved text\n..."
        - "Chunk 1: resolved text\nChunk 2: resolved text\n..."

        Fallback: return empty list on parse failure (handled by caller).

        Args:
            response: Raw LLM response containing numbered sections
            expected_count: Number of chunks expected in response

        Returns:
            List of resolved chunks in order, or empty list on failure
        """
        if not response or not response.strip():
            return []

        # Try to match numbered patterns with optional "Chunk" prefix:
        # "1. text", "[1] text", "Chunk 1: text", "1) text", etc.
        pattern = r"(?:^|\n)(?:\s*Chunk)?\s*(?:\[)?(\d+)(?:\]|:|\.|\))?(?:\s*(?:Chunk|Text)?:)?\s*(.+?)(?=\n(?:\s*Chunk)?\s*(?:\[)?\d+|\Z)"

        matches = re.findall(pattern, response, re.DOTALL | re.MULTILINE)
        if not matches:
            return []

        # Sort by chunk number to ensure order
        matches_sorted = sorted(matches, key=lambda x: int(x[0]))

        # Extract just the resolved text
        resolved = [text.strip() for _, text in matches_sorted]

        # Validate: we should have close to expected_count
        if len(resolved) < expected_count * 0.8:  # Allow 20% tolerance
            return []

        # Return only up to expected_count
        return resolved[:expected_count]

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
        use_parallel: bool = False,
        max_workers: int = 5,
    ) -> list[str]:
        """Resolve pronouns and references in multiple chunks efficiently via batching.

        Processes multiple chunks in batches via LLM calls. Batching alone provides
        significant quality benefits (better context understanding). Parallelism is
        disabled by default due to rate limiter constraints.

        IMPORTANT: The rate limiter (max_calls_per_second=0.5) serializes all parallel
        threads, making parallelism ineffective without significant refactoring. The batch
        processing itself (combining 5 chunks) provides quality benefits and is always used.

        Args:
            texts: List of text chunks to resolve
            contexts: List of context strings (parallel to texts), or None for all chunks
            batch_size: Maximum chunks per LLM call (default 5)
            use_parallel: If True, launch batch calls in parallel. DISABLED BY DEFAULT because
                the global rate limiter serializes threads. Future: implement per-batch rate
                limiting to enable true parallelism. (default False)
            max_workers: Maximum parallel workers if use_parallel=True (default 5)

        Returns:
            List of resolved texts, same length as input texts, in original order.
            On partial failure, returns originals for failed chunks.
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
        for batch_start in range(0, len(texts), batch_size):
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

    def _process_batch_single(self, batch_texts: list[str], batch_contexts: list[str | None]) -> tuple[list[str], bool]:
        """Process a single batch and return (resolved_texts, success)."""
        batch_prompt = self._build_batch_prompt(batch_texts, batch_contexts)
        try:
            response = self._call_llm_with_prompt([{"role": "user", "content": batch_prompt}])

            if response:
                resolved_batch = self._parse_batch_response(response, len(batch_texts))
                if resolved_batch and len(resolved_batch) == len(batch_texts):
                    return (resolved_batch, True)

            # Parse failed, fall back to sequential
            return (batch_texts, False)

        except Exception as e:
            print(f"Batch resolution error: {e}")
            return (batch_texts, False)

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
        """Process batches in parallel using ThreadPoolExecutor.

        NOTE: Parallelism is currently ineffective due to the global rate limiter
        serializing all threads. This method exists for future optimization when
        rate limiting is refactored to be per-batch.
        """
        resolved_all = [None] * sum(len(b[0]) for b in batches)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all batch jobs
            future_to_batch = {}
            for batch_entry in batches:
                batch_texts, batch_contexts, batch_start, batch_end, already_resolved = batch_entry

                if already_resolved is not None:
                    # Already resolved (from recursive split) - store directly
                    for j, text in enumerate(already_resolved):
                        resolved_all[batch_start + j] = text
                else:
                    # Submit new batch for processing
                    future = executor.submit(self._process_batch_single, batch_texts, batch_contexts)
                    future_to_batch[future] = (batch_start, batch_texts, batch_contexts)

            # Collect results as they complete
            for future in as_completed(future_to_batch):
                batch_start, batch_texts, batch_contexts = future_to_batch[future]
                try:
                    resolved_batch, success = future.result()

                    if success:
                        # Store in correct position
                        for j, text in enumerate(resolved_batch):
                            resolved_all[batch_start + j] = text
                    else:
                        # Fall back to sequential per-chunk resolution
                        for j, (text, context) in enumerate(zip(batch_texts, batch_contexts)):
                            resolved = self.resolve_references(text, context)
                            resolved_all[batch_start + j] = resolved

                except Exception as e:
                    print(f"Parallel batch processing error: {e}")
                    # Fall back to sequential resolution
                    for j, (text, context) in enumerate(zip(batch_texts, batch_contexts)):
                        resolved = self.resolve_references(text, context)
                        resolved_all[batch_start + j] = resolved

        return resolved_all
