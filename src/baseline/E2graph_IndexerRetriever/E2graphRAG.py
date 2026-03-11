from __future__ import annotations

from src.architecture.Chunking import Chunk
from src.architecture.RAG import RAG
from src.baseline.baselineChunker import BaselineChunker
from src.baseline.E2graph_IndexerRetriever.E2graph_IndexerRetriever import E2_graph_IndexerRetriever
from src.baseline.mistralInference import MistralInference
from src.models.document import SourceDocument

try:
    from src.extensions.Propositions import PropositionExtractor
except ImportError:
    PropositionExtractor = None  # type: ignore[assignment,misc]


class E2GraphRAG(RAG):
    """E2graph RAG with optional proposition-based indexing (small-to-big).

    Normal mode  (proposition_extractor=None)
    -----------------------------------------
    Documents → chunks → E2Graph index → retrieve → LLM

    Proposition mode  (proposition_extractor=PropositionExtractor())
    ----------------------------------------------------------------
    Documents → chunks ─┐
                        │  PropositionExtractor
                        ↓
                propositions  ──────────────────→ E2Graph index
                (1 sentence each,                       │
                precise for entity                      │ retrieve
                matching & embeddings)                  ↓
                                            raw proposition chunks
                                                        │
                                            _apply_small_to_big   ← each proposition is
                                                        │            swapped for its full
                                            parent chunks (dedup)   source chunk
                                                        │
                                                        LLM

    Note: E2Graph reconstructs Chunk objects internally, so proposition
    metadata does not survive retrieval.  The parent mapping is kept in
    `_leaf_to_parent` (built at index time) and looked up by leaf-node ID,
    which format_res preserves in metadata["leaf_ids"].
    """

    def __init__(
        self,
        proposition_extractor: "PropositionExtractor | None" = None,
    ) -> None:
        chunker = BaselineChunker()
        indexer = E2_graph_IndexerRetriever()
        inference = MistralInference()
        super().__init__(chunker, indexer, inference)

        self.proposition_extractor = proposition_extractor
        # "leaf_i" → parent chunk text
        # Populated in initialize_from_documents, consumed in _apply_small_to_big.
        self._leaf_to_parent: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def initialize_from_documents(self, documents: list[SourceDocument]) -> None:
        """Chunk, extract entities, generate entity-aware propositions, then index.

        Pipeline (with proposition_extractor)
        --------------------------------------
        1. Chunker splits documents into normal-sized chunks (e.g. 512 tokens).
        2. E2Graph's NLP extractor identifies named entities in each chunk.
        3. PropositionExtractor rewrites each chunk into atomic propositions
           anchored to those entities (entity-aware prompt + JSON output).
        4. leaf ID ("leaf_i") → parent chunk text  is stored in _leaf_to_parent.
        5. Only propositions are sent to E2Graph for indexing.

        Why entity extraction BEFORE propositions?
        -------------------------------------------
        The full original chunk yields a richer entity list than individual
        short propositions would.  Grounding propositions in those pre-extracted
        entities ensures consistency between the graph's node vocabulary and the
        proposition text, and avoids re-introducing pronouns or aliases.

        Without proposition_extractor
        ------------------------------
        Identical to the base RAG behaviour.
        """
        chunked_documents = self.chunker.chunk(documents)
        all_chunks: list[Chunk] = []
        for chunked_document in chunked_documents:
            all_chunks.extend(chunked_document.chunks)

        if self.proposition_extractor is not None:
            self._leaf_to_parent.clear()
            proposition_chunks: list[Chunk] = []
            leaf_index = 0

            # Reuse the NLP extractor already configured in the E2Graph database
            # (SpacyExtractor or BERTExtractor, set at E2GraphRAG construction time).
            nlp = self.indexer_retriever.database.nlp

            for chunk in all_chunks:
                # Step 1 — extract named entities from the full original chunk.
                extracted = nlp.naive_extract_graph(chunk.content)
                entities: list[str] = extracted.get("nouns", [])

                # Step 2 — generate entity-aware propositions.
                props = self.proposition_extractor.chunk_to_propositions_with_entities(
                    chunk, entities
                )
                for prop in props:
                    # E2Graph indexes proposition_chunks as leaf_0, leaf_1, …
                    # in insertion order.  Map that to the source chunk.
                    self._leaf_to_parent[f"leaf_{leaf_index}"] = chunk.content
                    leaf_index += 1
                    proposition_chunks.append(prop)

            self.indexer_retriever.index(proposition_chunks)
        else:
            self.indexer_retriever.index(all_chunks)

    # ------------------------------------------------------------------
    # Small-to-big expansion
    # ------------------------------------------------------------------

    def _apply_small_to_big(self, chunks: list[Chunk]) -> list[Chunk]:
        """Replace each retrieved proposition with its full parent chunk.

        E2Graph rebuilds Chunk objects from its internal tree, losing all
        proposition metadata.  However, format_res preserves the leaf-node
        IDs in ``metadata["leaf_ids"]``.  Parent lookup uses
        ``_leaf_to_parent`` (a dict[leaf_id, parent_text] built at index
        time), keyed by those leaf IDs.

        Rules
        -----
        - If the chunk's metadata contains ``leaf_ids`` and any of those IDs
          is a key in _leaf_to_parent → replace its content with the parent text.
        - If multiple propositions share the same parent (common case)
          → keep only the first occurrence (dedup by parent text).
        - If _leaf_to_parent is empty (no proposition mode)
          → return chunks unchanged.

        Args:
            chunks: Raw chunks returned by E2Graph retrieval.

        Returns:
            List of chunks with propositions expanded to parent text, deduplicated.
        """
        if not self._leaf_to_parent:
            return chunks

        expanded: list[Chunk] = []
        seen: set[str] = set()

        for chunk in chunks:
            leaf_ids: list[str] = chunk.metadata.get("leaf_ids", [])
            parent_text: str | None = None
            for lid in leaf_ids:
                parent_text = self._leaf_to_parent.get(lid)
                if parent_text is not None:
                    break

            if parent_text is None:
                # Normal chunk — not a proposition, pass through.
                if chunk.content not in seen:
                    seen.add(chunk.content)
                    expanded.append(chunk)
            else:
                # Proposition chunk — expand to parent, skip if already added.
                if parent_text in seen:
                    continue
                seen.add(parent_text)
                expanded.append(
                    Chunk(
                        content=parent_text,
                        metadata={k: v for k, v in chunk.metadata.items()
                                  if k not in ("parent_content", "leaf_ids")},
                        document_id=chunk.document_id,
                        document_title=chunk.document_title,
                        page_span=chunk.page_span,
                    )
                )

        return expanded

    # ------------------------------------------------------------------
    # Retrieval — single override, covers all public paths
    # ------------------------------------------------------------------

    def retrieve_with_queries(self, queries: list[str], top_k: int = 5) -> list[Chunk]:
        """Retrieve chunks and apply small-to-big expansion when active.

        Overriding this single method transparently upgrades all callers:
          - answer_question          uses retrieve_with_queries
          - retrieved_chunks_for_prompt  uses retrieve_with_queries
          - retrieve_dataset         uses retrieve_with_queries
        """
        raw_chunks = super().retrieve_with_queries(queries, top_k=top_k)
        return self._apply_small_to_big(raw_chunks)
