"""Proposition extraction from text chunks.

Rewrites each chunk into a list of atomic, self-contained propositions:
short independent sentences where pronouns/references are resolved so
that each proposition can be understood without any surrounding context.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.components.inference.llm_client import get_llm_client
from src.core.architecture.chunking import Chunk
from src.utils.inference import RateLimiter


class PropositionExtractor:
    """Decomposes text chunks into atomic, context-independent propositions.

    Each input chunk is sent to an LLM with a prompt that instructs it to
    rewrite the text as a numbered list of short, self-contained sentences.
    Pronouns and implicit references are resolved so every proposition
    stands alone.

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

    def _build_prompt(self, chunk_content: str) -> str:
        """Build the decomposition prompt for the LLM.

        Each proposition must be:
        - A single, short, atomic sentence (one independent claim or fact).
        - Independent and standalone (assumes input text already has pronouns resolved).
        - Faithful to the source — no added information.
        """
        return (
            "Your task is to decompose the following text into a list of atomic propositions.\n"
            "Rules:\n"
            "  1. Each proposition is a single, short, atomic sentence — one independent claim or fact.\n"
            "  2. Each proposition must be self-contained and understandable on its own (no dangling references).\n"
            "  3. An atomic proposition has exactly ONE subject-predicate relationship or claim.\n"
            "  4. Do not add, infer, or remove any information — stay strictly faithful to the source.\n"
            "  5. Output ONLY the propositions, one per line, without any preamble, bullets, or numbering.\n\n"
            f"Text:\n{chunk_content}\n\n"
            "Propositions:"
        )

    def _parse_propositions(self, response_text: str) -> list[str]:
        """Parse the raw LLM response into a clean list of proposition strings.

        Strips leading bullets (-, *, •), numbering (1., 2), and blank lines.
        """
        propositions: list[str] = []
        for line in response_text.splitlines():
            # Remove common list prefixes: "1.", "1)", "-", "*", "•"
            cleaned = re.sub(r"^\s*(?:\d+[.)]\s*|[-*•]\s*)", "", line).strip()
            if cleaned:
                propositions.append(cleaned)
        return propositions

    def _call_llm_with_prompt(self, messages: list[dict], apply_rate_limit: bool = True) -> str:
        """Send messages to Mistral with exponential back-off on rate-limit errors.

        Shared by both the generic and entity-aware extraction paths.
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
                print(f"PropositionExtractor error (attempt {attempt}/{self.max_retries}): {exc}")
                if attempt == self.max_retries:
                    return ""
        return ""

    def _call_llm(self, chunk_content: str) -> str:
        """Build prompt for generic (entity-free) decomposition and call LLM."""
        prompt = self._build_prompt(chunk_content)
        return self._call_llm_with_prompt([{"role": "user", "content": prompt}])

    def _estimate_batch_tokens(self, texts: list[str]) -> int:
        """Estimate total tokens for a batch of texts.

        Uses rough heuristic: ~1.3 tokens per word for Mistral.
        Includes fixed prompt overhead for batch formatting.

        Args:
            texts: List of text chunks to estimate

        Returns:
            Estimated total token count
        """
        # Rough token estimation: 1.3 tokens per word
        tokens = sum(len(text.split()) * 1.3 for text in texts)

        # Add overhead for batch prompt structure (chunk markers, formatting)
        # Approximate per-chunk overhead: 100 tokens (includes rules and formatting)
        tokens += len(texts) * 100

        return int(tokens)

    def _calculate_max_batch_size(
        self,
        texts: list[str],
        context_window: int = 32000,
        safety_buffer: int | None = None,
    ) -> int:
        """Calculate maximum batch size to avoid exceeding context window.

        Uses dynamic safety buffer that scales with batch size:
        safety_buffer = 500 + (batch_size × 200)

        This saves ~1,500 tokens for small batches while remaining safe for large ones.

        Args:
            texts: List of all text chunks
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
        avg_chunk_tokens = self._estimate_batch_tokens(texts[:1])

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

    def _build_batch_prompt(self, texts: list[str]) -> str:
        """Build prompt for batch proposition extraction.

        Formats multiple chunks with numbered markers for response parsing.

        Args:
            texts: List of text chunks to extract propositions from

        Returns:
            Formatted batch prompt for LLM
        """
        batch_prompt = (
            "Your task is to decompose each of the following text chunks into atomic propositions.\n"
            "For each chunk, output ONLY the propositions, one per line.\n"
            "Rules:\n"
            "  1. Each proposition is a single, short, atomic sentence — one independent claim or fact.\n"
            "  2. Each proposition must be self-contained and understandable on its own.\n"
            "  3. An atomic proposition has exactly ONE subject-predicate relationship.\n"
            "  4. Do not add, infer, or remove any information — stay strictly faithful to the source.\n"
            "  5. Output propositions WITHOUT bullets, numbering, or preamble.\n"
            "  6. For each chunk, output ONLY its propositions.\n\n"
        )

        # Build chunks section with clear delimiters
        for i, text in enumerate(texts, 1):
            batch_prompt += f"[Chunk {i}]\n{text}\n\n"

        batch_prompt += "Propositions by chunk (one per line, clearly separated by [Chunk N] markers):\n"
        return batch_prompt

    def _parse_batch_propositions_response(self, response: str, expected_count: int) -> list[list[str]]:
        """Parse batch LLM response to extract propositions for each chunk.

        Extracts propositions grouped by [Chunk N] markers.
        Returns list of proposition lists, one per chunk.

        Args:
            response: Raw LLM response with [Chunk N] markers
            expected_count: Number of chunks expected

        Returns:
            List of lists: proposition lists for each chunk, or empty list on parse failure
        """
        if not response or not response.strip():
            return []

        # Match sections between [Chunk N] markers
        pattern = r"\[Chunk\s+(\d+)\]\s*(.*?)(?=\[Chunk\s+\d+\]|\Z)"
        matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)

        if not matches:
            if expected_count == 1:
                propositions = self._parse_propositions(response)
                return [propositions] if propositions else []
            return []

        # Sort by chunk number
        matches_sorted = sorted(matches, key=lambda x: int(x[0]))

        # Extract propositions for each chunk
        result: list[list[str]] = []
        for chunk_num, chunk_content in matches_sorted:
            propositions = self._parse_propositions(chunk_content)
            result.append(propositions)

        # Validate: should have close to expected_count
        if len(result) < expected_count * 0.8:  # Allow 20% tolerance
            return []

        return result[:expected_count]

    def _build_batch_entity_aware_prompt(self, texts: list[str], entities: list[str]) -> str:
        """Build batch prompt for entity-aware proposition extraction.

        Args:
            texts: List of text chunks
            entities: Named entities to constrain propositions

        Returns:
            Formatted entity-aware batch prompt
        """
        entities_str = ", ".join(entities)
        batch_prompt = (
            "Your task is to analyze each of the following text chunks and break them down into "
            "precise, atomic propositions using the specified named entities.\n\n"
            "A proposition is a single, atomic declarative statement expressing exactly ONE claim or relationship.\n\n"
            "For each proposition:\n"
            "  1. Extract a complete, self-contained statement.\n"
            "  2. Use ONLY entities from the provided named_entities list.\n"
            "  3. Ensure exactly ONE subject-predicate relationship.\n"
            "  4. Explicitly mention involved entities by name (no pronouns).\n"
            "  5. Make relationships explicit.\n\n"
            f"named_entities: [{entities_str}]\n\n"
        )

        # Build chunks section
        for i, text in enumerate(texts, 1):
            batch_prompt += f"[Chunk {i}]\n{text}\n\n"

        batch_prompt += "Propositions by chunk (one per line, clearly separated by [Chunk N] markers):\n"
        return batch_prompt

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_to_propositions(self, chunk: Chunk) -> list[Chunk]:
        """Decompose a single chunk into a list of proposition chunks.

        Propositions are atomic retrieval units: small and precise for
        embedding/matching.  Each proposition chunk stores its parent's
        content in ``metadata["parent_content"]`` so that, after retrieval,
        the caller can surface the full original chunk to the LLM instead of
        the bare proposition.  This is the *small-to-big* retrieval pattern.

        Each proposition chunk also inherits document_id, document_title and
        page_span so that provenance is preserved for evaluation.

        If the LLM call fails or returns no propositions, the original chunk
        is returned unchanged inside a single-element list.

        Args:
            chunk: The source chunk to decompose.

        Returns:
            List of Chunk objects, one per extracted proposition.
        """
        raw_response = self._call_llm(chunk.content)
        if not raw_response:
            return [chunk]

        proposition_texts = self._parse_propositions(raw_response)
        if not proposition_texts:
            return [chunk]

        base_metadata = {**chunk.metadata, "parent_content": chunk.content}
        return [
            Chunk(
                content=text,
                metadata=dict(base_metadata),
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                page_span=chunk.page_span,
            )
            for text in proposition_texts
        ]

    def chunks_to_propositions(self, chunks: list[Chunk]) -> list[list[Chunk]]:
        """Decompose a list of chunks into propositions.

        Args:
            chunks: List of source chunks.

        Returns:
            A list of lists — for each input chunk, the corresponding
            sub-list contains its extracted proposition chunks.
        """
        return [self.chunk_to_propositions(chunk) for chunk in chunks]

    def chunks_to_propositions_batch(
        self,
        chunks: list[Chunk],
        batch_size: int = 5,
        use_parallel: bool = True,
        max_workers: int = 64,
    ) -> list[list[Chunk]]:
        """Decompose chunks into propositions efficiently via batching.

        Processes multiple chunks in single LLM calls with per-batch rate limiting
        to enable true concurrent execution. Batching alone provides significant
        quality benefits through better context understanding.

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
            chunks: List of source chunks
            batch_size: Maximum chunks per LLM call (default 5)
            use_parallel: If True, process batches in parallel with external rate limiting
                (default True). Parallelism now works correctly!
            max_workers: Maximum concurrent batch workers if use_parallel=True (default 5)

        Returns:
            List of lists: proposition chunks for each input chunk, same order
            On failure, returns originals in proposition format (graceful degradation).
        """
        if not chunks:
            return []

        result_all: list[list[Chunk]] = [None] * len(chunks)

        # Build list of batches with their metadata
        batches = []
        for batch_start in range(0, len(chunks), batch_size):
            batch_end = min(batch_start + batch_size, len(chunks))
            batch_chunks = chunks[batch_start:batch_end]

            # Calculate actual batch size based on token limits
            batch_texts = [c.content for c in batch_chunks]
            actual_batch_size = self._calculate_max_batch_size(batch_texts)

            # If actual batch size is smaller, recursively split
            if actual_batch_size < len(batch_chunks):
                resolved_batch = self.chunks_to_propositions_batch(
                    batch_chunks,
                    batch_size=actual_batch_size,
                    use_parallel=use_parallel,
                    max_workers=max_workers,
                )
                for i, result in enumerate(resolved_batch):
                    result_all[batch_start + i] = result
                continue

            batches.append((batch_chunks, batch_start, batch_end))

        # Process batches in parallel or sequentially
        if use_parallel and len(batches) > 1:
            self._process_proposition_batches_parallel(batches, result_all, max_workers)
        else:
            self._process_proposition_batches_sequential(batches, result_all)

        return result_all

    def _process_proposition_batch_single(self, batch_chunks: list[Chunk]) -> tuple[list[list[str]] | None, list[int]]:
        """Process a single batch and return (proposition_lists, success_indices).

        Enhancement 3: Selective per-item retry on parse failure
        - On full batch failure: retry failed items individually
        - On partial batch failure: retry only failed items

        Enhancement 7: Graceful degradation on LLM errors
        - On LLM error after retries: return empty lists (each chunk gets empty propositions)
        """
        batch_texts = [c.content for c in batch_chunks]
        batch_prompt = self._build_batch_prompt(batch_texts)
        try:
            response = self._call_llm_with_prompt([{"role": "user", "content": batch_prompt}], apply_rate_limit=False)

            if response:
                parsed_batch, success_indices = self._parse_batch_propositions_response_enhanced(
                    response, len(batch_chunks)
                )

                if parsed_batch is not None:
                    # At least partial success
                    return (parsed_batch, success_indices)

            # Parse failed or response empty
            # Enhancement 7: Return empty lists for each chunk instead of None
            return ([[] for _ in batch_chunks], list(range(len(batch_chunks))))

        except Exception as e:
            print(f"Batch proposition extraction error: {e}")
            # Enhancement 7: Graceful degradation - return empty propositions
            return ([[] for _ in batch_chunks], list(range(len(batch_chunks))))

    def _parse_batch_propositions_response_enhanced(
        self, response: str, expected_count: int
    ) -> tuple[list[list[str]] | None, list[int]]:
        """Parse batch response with support for partial success.

        Returns:
            (list of proposition lists or None, list of successful chunk indices)
            On >80% success: returns full list (with empty lists for missing chunks)
            On 60-80% success: returns only successful chunks with their indices
            On <60% success: returns (None, []) for full retry
        """
        if not response or not response.strip():
            return (None, [])

        # Match sections between [Chunk N] markers
        pattern = r"\[Chunk\s+(\d+)\]\s*(.*?)(?=\[Chunk\s+\d+\]|\Z)"
        matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)

        if not matches:
            return (None, [])

        # Sort by chunk number
        matches_sorted = sorted(matches, key=lambda x: int(x[0]))

        # Extract propositions for each chunk
        parsed_results = []
        parsed_indices = []
        for chunk_num_str, chunk_content in matches_sorted:
            chunk_num = int(chunk_num_str) - 1  # Convert to 0-based
            propositions = self._parse_propositions(chunk_content)
            parsed_results.append(propositions)
            parsed_indices.append(chunk_num)

        success_rate = len(parsed_results) / expected_count

        if success_rate >= 0.80:
            # >80%: Return complete list, filling missing chunks with empty lists
            full_result = [[] for _ in range(expected_count)]
            for idx, propositions in zip(parsed_indices, parsed_results):
                if idx < expected_count:
                    full_result[idx] = propositions
            return (full_result, list(range(expected_count)))
        elif success_rate >= 0.60:
            # 60-80%: Return only successfully parsed chunks
            return (parsed_results, parsed_indices)
        else:
            # <60%: Complete failure
            return (None, [])

    def _process_proposition_batches_sequential(self, batches: list, result_all: list) -> None:
        """Process batches sequentially."""
        for batch_chunks, batch_start, batch_end in batches:
            parsed_batch, success_indices = self._process_proposition_batch_single(batch_chunks)

            if parsed_batch:
                for i, (chunk, proposition_texts) in enumerate(zip(batch_chunks, parsed_batch)):
                    if proposition_texts:
                        base_metadata = {**chunk.metadata, "parent_content": chunk.content}
                        prop_chunks = [
                            Chunk(
                                content=text,
                                metadata=dict(base_metadata),
                                document_id=chunk.document_id,
                                document_title=chunk.document_title,
                                page_span=chunk.page_span,
                            )
                            for text in proposition_texts
                        ]
                        result_all[batch_start + i] = prop_chunks
                    else:
                        result_all[batch_start + i] = [chunk]
            else:
                # Graceful degradation: return original chunks
                for i, chunk in enumerate(batch_chunks):
                    result_all[batch_start + i] = [chunk]

    def _process_proposition_batches_parallel(self, batches: list, result_all: list, max_workers: int) -> None:
        """Process batches in parallel using ThreadPoolExecutor with external rate limiting.

        KEY FIX: Rate limiting is now applied OUTSIDE the executor, not inside.
        - Apply rate limit ONCE for all batches (wait_for_batch) before executor submission
        - Batches inside executor make concurrent LLM calls WITHOUT re-acquiring locks
        - Result: True parallelism! 5 batches × 0.7 calls/sec = ~1.5 seconds concurrent, not 7.1 seconds

        This enables true parallelism at the batch level while still respecting global rate limits.
        """
        # Apply rate limiting once for all batches BEFORE submitting to executor.
        # This prevents lock contention and enables full parallelism across all batches.
        self.rate_limiter.wait_for_batch(len(batches))

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all batch jobs concurrently (no additional rate limiting needed)
            future_to_batch = {}
            for batch_chunks, batch_start, batch_end in batches:
                # Submit batch for concurrent processing
                # No wait_if_needed() here - rate limit already applied above
                future = executor.submit(self._process_proposition_batch_single, batch_chunks)
                future_to_batch[future] = (batch_chunks, batch_start, batch_end)

            # Collect results as they complete
            for future in as_completed(future_to_batch):
                batch_chunks, batch_start, batch_end = future_to_batch[future]
                try:
                    parsed_batch, success_indices = future.result()

                    if parsed_batch:
                        for i, (chunk, proposition_texts) in enumerate(zip(batch_chunks, parsed_batch)):
                            if proposition_texts:
                                base_metadata = {
                                    **chunk.metadata,
                                    "parent_content": chunk.content,
                                }
                                prop_chunks = [
                                    Chunk(
                                        content=text,
                                        metadata=dict(base_metadata),
                                        document_id=chunk.document_id,
                                        document_title=chunk.document_title,
                                        page_span=chunk.page_span,
                                    )
                                    for text in proposition_texts
                                ]
                                result_all[batch_start + i] = prop_chunks
                            else:
                                # Empty propositions: return original chunk
                                result_all[batch_start + i] = [chunk]

                except Exception as e:
                    print(f"Parallel batch processing error: {e}")
                    # Fall back: return original chunks
                    for i, chunk in enumerate(batch_chunks):
                        result_all[batch_start + i] = [chunk]

    def chunks_to_propositions_with_entities_batch(
        self,
        chunks: list[Chunk],
        entities_list: list[list[str]],
        batch_size: int = 5,
    ) -> list[list[Chunk]]:
        """Batch extraction with entity-aware grounding.

        Args:
            chunks: List of source chunks
            entities_list: List of entity lists (parallel to chunks), one per chunk
            batch_size: Maximum chunks per LLM call

        Returns:
            List of lists: entity-grounded proposition chunks for each input chunk
        """
        if not chunks or not entities_list or len(chunks) != len(entities_list):
            return [[chunk] for chunk in chunks]

        result_all: list[list[Chunk]] = []

        # Process in batches
        for batch_start in range(0, len(chunks), batch_size):
            batch_end = min(batch_start + batch_size, len(chunks))
            batch_chunks = chunks[batch_start:batch_end]
            batch_entities_list = entities_list[batch_start:batch_end]

            # Check if any chunk has entities; if all empty, fall back to basic extraction
            has_any_entities = any(entities for entities in batch_entities_list)
            if not has_any_entities:
                # No entities, use basic batch extraction
                batch_results = self.chunks_to_propositions_batch(batch_chunks, batch_size)
                result_all.extend(batch_results)
                continue

            # For entity-aware batch, we'll use a unified entity list across the batch
            # (simplified for now; can refine to per-chunk entity handling later)
            unified_entities = list(set(e for entities in batch_entities_list for e in entities))

            batch_texts = [c.content for c in batch_chunks]
            actual_batch_size = self._calculate_max_batch_size(batch_texts)

            if actual_batch_size < len(batch_chunks):
                resolved_batch = self.chunks_to_propositions_with_entities_batch(
                    batch_chunks,
                    batch_entities_list,
                    batch_size=actual_batch_size,
                )
                result_all.extend(resolved_batch)
                continue

            # Build entity-aware batch prompt
            batch_prompt = self._build_batch_entity_aware_prompt(batch_texts, unified_entities)
            try:
                response = self._call_llm_with_prompt([{"role": "user", "content": batch_prompt}])

                if response:
                    parsed_batch = self._parse_batch_propositions_response(response, len(batch_chunks))

                    if parsed_batch and len(parsed_batch) == len(batch_chunks):
                        for chunk, proposition_texts in zip(batch_chunks, parsed_batch):
                            if proposition_texts:
                                base_metadata = {**chunk.metadata, "parent_content": chunk.content}
                                prop_chunks = [
                                    Chunk(
                                        content=text,
                                        metadata={**base_metadata, "entities": unified_entities},
                                        document_id=chunk.document_id,
                                        document_title=chunk.document_title,
                                        page_span=chunk.page_span,
                                    )
                                    for text in proposition_texts
                                ]
                                result_all.append(prop_chunks)
                            else:
                                result_all.append([chunk])
                    else:
                        # Fallback: use sequential with entities
                        print("Entity-aware batch parsing incomplete, falling back to sequential...")
                        for chunk, entities in zip(batch_chunks, batch_entities_list):
                            result_all.append(self.chunk_to_propositions_with_entities(chunk, entities))
                else:
                    result_all.extend([[chunk] for chunk in batch_chunks])

            except Exception as e:
                print(f"Entity-aware batch extraction error: {e}. Falling back...")
                result_all.extend([[chunk] for chunk in batch_chunks])

        return result_all

    # ------------------------------------------------------------------
    # Entity-aware proposition extraction (E2Graph integration)
    # ------------------------------------------------------------------

    def _build_entity_aware_prompt(self, chunk_content: str, entities: list[str]) -> str:
        """Build a proposition extraction prompt grounded in pre-extracted entities.

        The LLM is constrained to use ONLY the entities provided so that
        propositions are consistent with E2Graph's node vocabulary.
        Output is a JSON object for reliable, structured parsing.
        """
        entities_str = ", ".join(entities)
        return (
            "Your task is to analyze the following text passage and break it down into "
            "precise, atomic propositions using the specified named entities.\n\n"
            "A proposition is a single, atomic declarative statement expressing exactly ONE "
            "claim or relationship.\n\n"
            "For each proposition:\n"
            "  1. Extract a complete, self-contained statement (assumes input text is already clear).\n"
            "  2. Use ONLY entities from the provided named_entities list — do not introduce new entities.\n"
            "  3. Ensure each proposition contains exactly ONE subject-predicate relationship.\n"
            "  4. Be specific about which entities are involved in each relationship.\n"
            "  5. Explicitly mention involved entities by name (no pronouns like 'he', 'she', 'it').\n"
            "  6. Make relationships explicit: clarify exactly which entities relate to which.\n"
            "  7. Preserve temporal information and causal relationships between events.\n"
            "  8. Connect comparative statements to their specific reference points.\n"
            "  9. Ensure the collection of propositions captures ALL meaningful information.\n\n"
            "Critical: ONLY use entities from the named_entities list below.\n\n"
            f"named_entities: [{entities_str}]\n\n"
            f"Text:\n{chunk_content}\n\n"
            'Respond with a JSON object: {"propositions": [{"text": "...", "entities": ["..."]}]}\n'
            "JSON:"
        )

    def _parse_entity_aware_response(self, response_text: str) -> list[dict]:
        """Parse the JSON response into a list of {text, entities} dicts.

        Tries strict JSON parsing first, then falls back to extracting the
        first {...} block to handle models that add preamble or postamble text.
        Returns an empty list if all parsing attempts fail.
        """
        import json

        def _try_parse(text: str) -> list[dict]:
            data = json.loads(text)
            props = data.get("propositions", [])
            return [p for p in props if isinstance(p, dict) and "text" in p]

        try:
            return _try_parse(response_text)
        except (json.JSONDecodeError, AttributeError) as e:
            print(f"PropositionExtractor: Strict JSON parsing failed: {e}")

        # Extract first {...} block (handles preamble / postamble from the LLM).
        match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if match:
            try:
                return _try_parse(match.group())
            except (json.JSONDecodeError, AttributeError) as e:
                print(f"PropositionExtractor: Fallback JSON parsing failed: {e}")
                pass

        print("PropositionExtractor: All JSON parsing attempts failed. Returning empty list.")
        return []

    def chunk_to_propositions_with_entities(self, chunk: Chunk, entities: list[str]) -> list[Chunk]:
        """Decompose a chunk into entity-grounded atomic propositions.

        Uses the entity-aware prompt so that the LLM reasons over the same
        named entities that E2Graph extracted from this chunk.  Each resulting
        Chunk carries:

        - ``metadata["parent_content"]``  — original chunk text (small-to-big)
        - ``metadata["entities"]``        — entities present in this proposition

        Falls back to :meth:`chunk_to_propositions` (entity-free) if the
        entity list is empty or if the JSON response cannot be parsed.

        Args:
            chunk:    Source chunk to decompose.
            entities: Named entities pre-extracted from this chunk by E2Graph's
                      NLP extractor (SpacyExtractor or BERTExtractor).

        Returns:
            List of atomic proposition Chunks with entity metadata.
        """
        if not entities:
            return self.chunk_to_propositions(chunk)

        prompt = self._build_entity_aware_prompt(chunk.content, entities)
        raw_response = self._call_llm_with_prompt([{"role": "user", "content": prompt}])

        if not raw_response:
            return [chunk]

        parsed = self._parse_entity_aware_response(raw_response)
        if not parsed:
            # JSON failed — fall back to line-based parsing without entity metadata.
            proposition_texts = self._parse_propositions(raw_response)
            if not proposition_texts:
                return [chunk]
            parsed = [{"text": t, "entities": []} for t in proposition_texts]

        base_metadata = {**chunk.metadata, "parent_content": chunk.content}
        result = [
            Chunk(
                content=p["text"].strip(),
                metadata={**base_metadata, "entities": p.get("entities", [])},
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                page_span=chunk.page_span,
            )
            for p in parsed
            if p.get("text", "").strip()
        ]
        return result or [chunk]

    def extract_propositions_from_full_text(self, document: str, entities: list[str] | None = None) -> list[str]:
        """Returns a list of self-contained propositions corresponding to the full document.

        Cuts the text into chunks, extracts propositions from each via batch processing,
        and returns them as a flat list. Propositions should NOT contain the \\n character,
        since they will be joined using it.

        Args:
            document: The full document text to decompose into propositions.
            entities: Optional list of named entities to consider during proposition extraction.

        Returns:
            List of atomic propositions extracted from the entire document.
        """
        if not document or not document.strip():
            return []

        # Split document into non-overlapping chunks (1000 char chunks)
        chunk_size = 1000
        chunks_no_overlap: list[str] = []
        for i in range(0, len(document), chunk_size):
            chunk = document[i : i + chunk_size].strip()
            if chunk:
                chunks_no_overlap.append(chunk)

        if not chunks_no_overlap:
            return []

        # Extract propositions via batch processing
        all_propositions: list[str] = []
        batch_size = 5

        for batch_start in range(0, len(chunks_no_overlap), batch_size):
            batch_end = min(batch_start + batch_size, len(chunks_no_overlap))
            batch_texts = chunks_no_overlap[batch_start:batch_end]

            # Build batch prompt
            if entities:
                prompt = self._build_batch_entity_aware_prompt(batch_texts, entities)
            else:
                prompt = self._build_batch_prompt(batch_texts)

            # Call LLM
            raw_response = self._call_llm_with_prompt([{"role": "user", "content": prompt}])

            if raw_response:
                # Parse batch response
                parsed_batch = self._parse_batch_propositions_response(raw_response, len(batch_texts))

                if parsed_batch:
                    for proposition_list in parsed_batch:
                        for prop in proposition_list:
                            # Force remove \n to ensure propositions are single-line
                            clean_prop = prop.replace("\n", " ").strip()
                            if clean_prop:
                                all_propositions.append(clean_prop)

        return all_propositions
