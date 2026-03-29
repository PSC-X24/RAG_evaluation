"""Proposition extraction from text chunks.

Rewrites each chunk into a list of atomic, self-contained propositions:
short independent sentences where pronouns/references are resolved so
that each proposition can be understood without any surrounding context.
"""

from __future__ import annotations

import os
import re
import time

from dotenv import load_dotenv
from mistralai.client import Mistral

from src.architecture.Chunking import Chunk
from src.classes import RateLimiter

load_dotenv()
_DEFAULT_API_KEY = os.getenv("MISTRAL_API_KEY")


class PropositionExtractor:
    """Decomposes text chunks into atomic, context-independent propositions.

    Each input chunk is sent to a Mistral LLM with a prompt that instructs
    it to rewrite the text as a numbered list of short, self-contained
    sentences.  Pronouns and implicit references are resolved so every
    proposition stands alone.

    Args:
        api_key: Mistral API key (defaults to MISTRAL_API_KEY env var).
        model: Mistral model to use.
        max_retries: Number of retry attempts on transient API errors.
        max_calls_per_second: Rate-limit for API calls.
    """

    def __init__(
        self,
        api_key: str = _DEFAULT_API_KEY,
        model: str = "mistral-small-latest",
        max_retries: int = 3,
        max_calls_per_second: float = 0.5,
    ) -> None:
        if not api_key:
            raise ValueError("MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file.")
        self.client = Mistral(api_key=api_key)
        self.model = model
        self.max_retries = max_retries
        self.rate_limiter = RateLimiter(max_calls_per_second=max_calls_per_second)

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

    def _call_llm_with_prompt(self, messages: list[dict]) -> str:
        """Send messages to Mistral with exponential back-off on rate-limit errors.

        Shared by both the generic and entity-aware extraction paths.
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
                print(f"PropositionExtractor error (attempt {attempt}/{self.max_retries}): {exc}")
                if attempt == self.max_retries:
                    return ""
        return ""

    def _call_llm(self, chunk_content: str) -> str:
        """Build prompt for generic (entity-free) decomposition and call LLM."""
        prompt = self._build_prompt(chunk_content)
        return self._call_llm_with_prompt([{"role": "user", "content": prompt}])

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

        Cuts the text into chunks with sliding window context, extracts propositions from each,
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

        # Split document into non-overlapping chunks (1000 char chunks for context)
        chunk_size = 1000
        chunks_no_overlap: list[str] = []
        for i in range(0, len(document), chunk_size):
            chunk = document[i : i + chunk_size].strip()
            if chunk:
                chunks_no_overlap.append(chunk)

        # Build sliding windows: each chunk gets context from up to 5 previous chunks
        prev_n = 5
        chunks_for_extraction: list[tuple[str, str]] = []
        for i, chunk in enumerate(chunks_no_overlap):
            start = max(0, i - prev_n)
            context = " ".join(chunks_no_overlap[start:i]).strip()
            chunks_for_extraction.append((chunk, context))

        # Extract propositions for each chunk with context
        all_propositions: list[str] = []
        for chunk, context in chunks_for_extraction:
            # Build prompt with context
            context_prefix = f"Context:\n{context}\n\n" if context else ""
            if entities:
                prompt = context_prefix + self._build_entity_aware_prompt(chunk, entities)
            else:
                prompt = context_prefix + self._build_prompt(chunk)

            raw_response = self._call_llm_with_prompt([{"role": "user", "content": prompt}])

            if raw_response:
                propositions = self._parse_propositions(raw_response)
                for prop in propositions:
                    # Force remove \n to ensure propositions are single-line
                    clean_prop = prop.replace("\n", " ").strip()
                    if clean_prop:
                        all_propositions.append(clean_prop)

        return all_propositions
