"""Tests for PropositionExtractor.

Structure
---------
Unit tests (no API calls)
    - test_parse_propositions_*  : pure parsing logic
    - test_build_prompt          : prompt format
    - test_chunk_to_propositions_*  : integration of sub-functions, _call_llm is mocked
    - test_chunks_to_propositions   : list-level behaviour, _call_llm is mocked

Integration test (real Mistral API call, skipped if no key)
    - test_integration_real_api  : end-to-end on a short French text
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Make sure the project root is on sys.path when the file is run directly.
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

load_dotenv()

from src.architecture.Chunking import Chunk
from src.extensions.Propositions import PropositionExtractor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_extractor() -> PropositionExtractor:
    """Return a PropositionExtractor whose Mistral client is a MagicMock."""
    extractor = PropositionExtractor.__new__(PropositionExtractor)
    extractor.client = MagicMock()
    extractor.model = "mistral-small-latest"
    extractor.max_retries = 3
    from src.classes import RateLimiter
    extractor.rate_limiter = RateLimiter(max_calls_per_second=100)  # no waiting in tests
    return extractor


def _chunk(content: str, doc_id: int = 1, title: str = "Doc", metadata: dict | None = None) -> Chunk:
    return Chunk(
        content=content,
        metadata=metadata or {},
        document_id=doc_id,
        document_title=title,
        page_span=[1],
    )


# ---------------------------------------------------------------------------
# _parse_propositions — pure unit tests (no mock needed)
# ---------------------------------------------------------------------------

class TestParsePropositions:
    def setup_method(self):
        self.ext = _make_extractor()

    def test_plain_lines(self):
        text = "The sky is blue.\nWater is wet.\nFire is hot."
        result = self.ext._parse_propositions(text)
        assert result == ["The sky is blue.", "Water is wet.", "Fire is hot."]

    def test_numbered_dot(self):
        text = "1. The sky is blue.\n2. Water is wet."
        result = self.ext._parse_propositions(text)
        assert result == ["The sky is blue.", "Water is wet."]

    def test_numbered_paren(self):
        text = "1) First proposition.\n2) Second proposition."
        result = self.ext._parse_propositions(text)
        assert result == ["First proposition.", "Second proposition."]

    def test_bullet_dash(self):
        text = "- First.\n- Second."
        result = self.ext._parse_propositions(text)
        assert result == ["First.", "Second."]

    def test_bullet_star(self):
        text = "* One.\n* Two."
        result = self.ext._parse_propositions(text)
        assert result == ["One.", "Two."]

    def test_bullet_unicode(self):
        text = "• Alpha.\n• Beta."
        result = self.ext._parse_propositions(text)
        assert result == ["Alpha.", "Beta."]

    def test_blank_lines_filtered(self):
        text = "First.\n\n\nSecond."
        result = self.ext._parse_propositions(text)
        assert result == ["First.", "Second."]

    def test_mixed_format(self):
        text = "1. First.\n- Second.\n* Third.\n• Fourth."
        result = self.ext._parse_propositions(text)
        assert result == ["First.", "Second.", "Third.", "Fourth."]

    def test_empty_string(self):
        assert self.ext._parse_propositions("") == []

    def test_only_whitespace(self):
        assert self.ext._parse_propositions("   \n\n  ") == []


# ---------------------------------------------------------------------------
# _build_prompt — structural checks
# ---------------------------------------------------------------------------

class TestBuildPrompt:
    def setup_method(self):
        self.ext = _make_extractor()

    def test_contains_chunk_content(self):
        prompt = self.ext._build_prompt("Jean is a developer.")
        assert "Jean is a developer." in prompt

    def test_contains_key_instructions(self):
        prompt = self.ext._build_prompt("any text")
        assert "self-contained" in prompt.lower() or "standalone" in prompt.lower() or "pronoun" in prompt.lower()

    def test_ends_with_propositions_marker(self):
        prompt = self.ext._build_prompt("any text")
        assert "Propositions:" in prompt


# ---------------------------------------------------------------------------
# chunk_to_propositions — with mocked _call_llm
# ---------------------------------------------------------------------------

class TestChunkToPropositions:
    def setup_method(self):
        self.ext = _make_extractor()

    def test_returns_list_of_chunks(self):
        chunk = _chunk("Marie loves Paris. She visits it every year.")
        with patch.object(self.ext, "_call_llm", return_value="Marie loves Paris.\nMarie visits Paris every year."):
            result = self.ext.chunk_to_propositions(chunk)
        assert isinstance(result, list)
        assert all(isinstance(c, Chunk) for c in result)

    def test_correct_proposition_contents(self):
        chunk = _chunk("Marie loves Paris. She visits it every year.")
        with patch.object(self.ext, "_call_llm", return_value="Marie loves Paris.\nMarie visits Paris every year."):
            result = self.ext.chunk_to_propositions(chunk)
        contents = [c.content for c in result]
        assert "Marie loves Paris." in contents
        assert "Marie visits Paris every year." in contents

    def test_metadata_propagated(self):
        chunk = _chunk("Some text.", doc_id=42, title="MyDoc", metadata={"source": "test"})
        with patch.object(self.ext, "_call_llm", return_value="Some text."):
            result = self.ext.chunk_to_propositions(chunk)
        for prop in result:
            assert prop.document_id == 42
            assert prop.document_title == "MyDoc"
            assert prop.page_span == [1]
            assert prop.metadata.get("source") == "test"

    def test_parent_content_stored_in_metadata(self):
        """Core small-to-big pattern: each proposition knows its parent."""
        original_text = "Marie loves Paris. She visits it every year."
        chunk = _chunk(original_text)
        with patch.object(self.ext, "_call_llm", return_value="Marie loves Paris.\nMarie visits Paris every year."):
            result = self.ext.chunk_to_propositions(chunk)
        for prop in result:
            assert prop.metadata.get("parent_content") == original_text

    def test_fallback_on_llm_failure(self):
        """If LLM returns empty string, return the original chunk unchanged."""
        chunk = _chunk("Some text.")
        with patch.object(self.ext, "_call_llm", return_value=""):
            result = self.ext.chunk_to_propositions(chunk)
        assert result == [chunk]

    def test_fallback_on_empty_parse(self):
        """If parsing yields no propositions, return the original chunk unchanged."""
        chunk = _chunk("Some text.")
        with patch.object(self.ext, "_call_llm", return_value="   \n\n  "):
            result = self.ext.chunk_to_propositions(chunk)
        assert result == [chunk]

    def test_original_metadata_not_mutated(self):
        """The source chunk's metadata dict must not be modified."""
        original_meta = {"key": "value"}
        chunk = _chunk("Text.", metadata=original_meta)
        with patch.object(self.ext, "_call_llm", return_value="Text."):
            self.ext.chunk_to_propositions(chunk)
        assert original_meta == {"key": "value"}, "Source metadata was mutated"

    def test_numbered_output_stripped(self):
        """LLM sometimes returns numbered lists; prefixes must be stripped."""
        chunk = _chunk("Alice founded Acme. She runs it today.")
        llm_output = "1. Alice founded Acme.\n2. Alice runs Acme today."
        with patch.object(self.ext, "_call_llm", return_value=llm_output):
            result = self.ext.chunk_to_propositions(chunk)
        assert result[0].content == "Alice founded Acme."
        assert result[1].content == "Alice runs Acme today."


# ---------------------------------------------------------------------------
# chunks_to_propositions — list-level behaviour
# ---------------------------------------------------------------------------

class TestChunksToPropositions:
    def setup_method(self):
        self.ext = _make_extractor()

    def test_returns_list_of_lists(self):
        chunks = [_chunk("Text A."), _chunk("Text B.")]
        with patch.object(self.ext, "_call_llm", return_value="Proposition."):
            result = self.ext.chunks_to_propositions(chunks)
        assert isinstance(result, list)
        assert len(result) == 2
        assert all(isinstance(sub, list) for sub in result)

    def test_each_sub_list_matches_chunk(self):
        chunks = [_chunk("A."), _chunk("B."), _chunk("C.")]
        with patch.object(self.ext, "_call_llm", side_effect=["Prop A.", "Prop B1.\nProp B2.", ""]):
            result = self.ext.chunks_to_propositions(chunks)
        assert len(result[0]) == 1
        assert len(result[1]) == 2
        assert result[2] == [chunks[2]]  # fallback on empty

    def test_empty_input(self):
        assert self.ext.chunks_to_propositions([]) == []


# ---------------------------------------------------------------------------
# E2GraphRAG._apply_small_to_big — unit tests (no API, no heavy deps)
# ---------------------------------------------------------------------------

<<<<<<< Updated upstream
def _make_indexer_retriever(leaf_to_parent: dict[str, str]):
    """Instantiate E2GraphIndexerRetriever bypassing the heavy __init__ (spacy, etc.).
=======
def _make_e2rag(leaf_to_parent: dict[str, str]):
    """Instantiate E2GraphRAG bypassing the heavy __init__ (LLM, spacy, etc.).
>>>>>>> Stashed changes

    The import is deferred so that pytest collection never triggers the
    module-level SpacyExtractor() default argument in E2Graph_database.
    On the first call, spacy.load is patched so that default arg resolves
    to a MagicMock instead of downloading en_core_web_lg.
    """
    import sys
<<<<<<< Updated upstream
    _e2g_module = "src.pipelines.E2graphRAG.E2graph_IndexerRetriever"
    if _e2g_module not in sys.modules:
        with patch("spacy.load", return_value=MagicMock()):
            from src.pipelines.E2graphRAG.E2graph_IndexerRetriever import E2GraphIndexerRetriever
    else:
        from src.pipelines.E2graphRAG.E2graph_IndexerRetriever import E2GraphIndexerRetriever  # noqa: PLC0415
    ir = E2GraphIndexerRetriever.__new__(E2GraphIndexerRetriever)
    ir._leaf_to_parent = dict(leaf_to_parent)
    return ir
=======
    _e2g_module = "src.baseline.E2graph_IndexerRetriever.E2graph_IndexerRetriever"
    if _e2g_module not in sys.modules:
        with patch("spacy.load", return_value=MagicMock()):
            from src.baseline.E2graph_IndexerRetriever.E2graphRAG import E2GraphRAG
    else:
        from src.baseline.E2graph_IndexerRetriever.E2graphRAG import E2GraphRAG  # noqa: PLC0415
    rag = E2GraphRAG.__new__(E2GraphRAG)
    rag._leaf_to_parent = dict(leaf_to_parent)
    return rag
>>>>>>> Stashed changes


class TestSmallToBig:
    """Verify that _apply_small_to_big correctly expands propositions to parents
    and that duplicates (multiple propositions sharing the same parent) are
    collapsed to a single chunk in the output — i.e. no doubles."""

    def test_no_map_passthrough(self):
        """Empty _leaf_to_parent → chunks returned unchanged."""
<<<<<<< Updated upstream
        ir = _make_indexer_retriever({})
        chunks = [_chunk("Any text.")]
        assert ir._apply_small_to_big(chunks) == chunks

    def test_single_proposition_expanded(self):
        """A proposition is replaced by its parent text (lookup via leaf ID)."""
        ir = _make_indexer_retriever({"leaf_0": "Jean was born in 1621. He wrote Fables."})
        chunk = _chunk("Jean was born in 1621.", doc_id=7, title="Bio",
                       metadata={"leaf_ids": ["leaf_0"]})
        result = ir._apply_small_to_big([chunk])
=======
        rag = _make_e2rag({})
        chunks = [_chunk("Any text.")]
        assert rag._apply_small_to_big(chunks) == chunks

    def test_single_proposition_expanded(self):
        """A proposition is replaced by its parent text (lookup via leaf ID)."""
        rag = _make_e2rag({"leaf_0": "Jean was born in 1621. He wrote Fables."})
        chunk = _chunk("Jean was born in 1621.", doc_id=7, title="Bio",
                       metadata={"leaf_ids": ["leaf_0"]})
        result = rag._apply_small_to_big([chunk])
>>>>>>> Stashed changes
        assert len(result) == 1
        assert result[0].content == "Jean was born in 1621. He wrote Fables."
        assert result[0].document_id == 7
        assert result[0].document_title == "Bio"

    def test_two_propositions_same_parent_no_double(self):
        """Core dedup guarantee: two propositions from the same parent → ONE chunk."""
        parent = "Jean was born in 1621. He wrote Fables between 1668 and 1694."
<<<<<<< Updated upstream
        ir = _make_indexer_retriever({"leaf_0": parent, "leaf_1": parent})
=======
        rag = _make_e2rag({"leaf_0": parent, "leaf_1": parent})
>>>>>>> Stashed changes
        prop1 = _chunk("Jean was born in 1621.", doc_id=1,
                       metadata={"leaf_ids": ["leaf_0"]})
        prop2 = _chunk("Jean wrote Fables between 1668 and 1694.", doc_id=1,
                       metadata={"leaf_ids": ["leaf_1"]})

<<<<<<< Updated upstream
        result = ir._apply_small_to_big([prop1, prop2])
=======
        result = rag._apply_small_to_big([prop1, prop2])
>>>>>>> Stashed changes

        assert len(result) == 1, (
            "Two propositions with the same parent must collapse into ONE chunk — no doubles."
        )
        assert result[0].content == parent

    def test_two_propositions_different_parents(self):
        """Two propositions from different parents → two distinct chunks (or one if same text)."""
        # Same parent text → dedup to one chunk
<<<<<<< Updated upstream
        ir = _make_indexer_retriever({
            "leaf_0": "Paris is the capital of France. It sits on the Seine.",
            "leaf_1": "Paris is the capital of France. It sits on the Seine.",
        })
        result = ir._apply_small_to_big([
=======
        rag = _make_e2rag({
            "leaf_0": "Paris is the capital of France. It sits on the Seine.",
            "leaf_1": "Paris is the capital of France. It sits on the Seine.",
        })
        result = rag._apply_small_to_big([
>>>>>>> Stashed changes
            _chunk("Paris is the capital of France.", metadata={"leaf_ids": ["leaf_0"]}),
            _chunk("Paris sits on the Seine.", metadata={"leaf_ids": ["leaf_1"]}),
        ])
        assert len(result) == 1  # same parent text → dedup

        # Truly different parents → two chunks
<<<<<<< Updated upstream
        ir2 = _make_indexer_retriever({
            "leaf_0": "Alice founded Acme Corp in 1990.",
            "leaf_1": "Bob has led Globex since 2005.",
        })
        result2 = ir2._apply_small_to_big([
=======
        rag2 = _make_e2rag({
            "leaf_0": "Alice founded Acme Corp in 1990.",
            "leaf_1": "Bob has led Globex since 2005.",
        })
        result2 = rag2._apply_small_to_big([
>>>>>>> Stashed changes
            _chunk("Alice founded Acme.", metadata={"leaf_ids": ["leaf_0"]}),
            _chunk("Bob leads Globex.", metadata={"leaf_ids": ["leaf_1"]}),
        ])
        assert len(result2) == 2
        assert result2[0].content == "Alice founded Acme Corp in 1990."
        assert result2[1].content == "Bob has led Globex since 2005."

    def test_unknown_chunk_passthrough(self):
        """A chunk with no leaf_ids (or no matching leaf) passes through unchanged."""
<<<<<<< Updated upstream
        ir = _make_indexer_retriever({"leaf_0": "Parent A."})
        normal_chunk = _chunk("Some unrelated text.")  # no leaf_ids in metadata
        result = ir._apply_small_to_big([normal_chunk])
=======
        rag = _make_e2rag({"leaf_0": "Parent A."})
        normal_chunk = _chunk("Some unrelated text.")  # no leaf_ids in metadata
        result = rag._apply_small_to_big([normal_chunk])
>>>>>>> Stashed changes
        assert len(result) == 1
        assert result[0].content == "Some unrelated text."

    def test_mixed_proposition_and_normal_chunks(self):
        """Props are expanded, normal chunks pass through, order is preserved."""
<<<<<<< Updated upstream
        ir = _make_indexer_retriever({"leaf_0": "Parent A full text."})
=======
        rag = _make_e2rag({"leaf_0": "Parent A full text."})
>>>>>>> Stashed changes
        chunks = [
            _chunk("Prop A.", metadata={"leaf_ids": ["leaf_0"]}),
            _chunk("Normal chunk — not a proposition."),
        ]
<<<<<<< Updated upstream
        result = ir._apply_small_to_big(chunks)
=======
        result = rag._apply_small_to_big(chunks)
>>>>>>> Stashed changes
        assert len(result) == 2
        assert result[0].content == "Parent A full text."
        assert result[1].content == "Normal chunk — not a proposition."

    def test_dedup_normal_chunks(self):
        """Without a prop map, chunks pass through unchanged (no dedup by content)."""
<<<<<<< Updated upstream
        ir = _make_indexer_retriever({})
        chunk = _chunk("Same text.")
        # _leaf_to_parent is empty → early return, no dedup performed.
        result = ir._apply_small_to_big([chunk, chunk])
=======
        rag = _make_e2rag({})
        chunk = _chunk("Same text.")
        # _leaf_to_parent is empty → early return, no dedup performed.
        result = rag._apply_small_to_big([chunk, chunk])
>>>>>>> Stashed changes
        assert len(result) == 2

    def test_parent_content_key_removed_from_metadata(self):
        """parent_content and leaf_ids must not appear in expanded chunk metadata."""
        parent = "Full parent text."
<<<<<<< Updated upstream
        ir = _make_indexer_retriever({"leaf_0": parent})
        prop = _chunk("Short prop.",
                      metadata={"leaf_ids": ["leaf_0"], "parent_content": parent, "source": "test"})
        result = ir._apply_small_to_big([prop])
=======
        rag = _make_e2rag({"leaf_0": parent})
        prop = _chunk("Short prop.",
                      metadata={"leaf_ids": ["leaf_0"], "parent_content": parent, "source": "test"})
        result = rag._apply_small_to_big([prop])
>>>>>>> Stashed changes
        assert "parent_content" not in result[0].metadata
        assert "leaf_ids" not in result[0].metadata
        assert result[0].metadata.get("source") == "test"


# ---------------------------------------------------------------------------
# Entity-aware proposition extraction — unit tests (mocked LLM)
# ---------------------------------------------------------------------------

class TestEntityAwarePropositions:
    """Tests for _build_entity_aware_prompt, _parse_entity_aware_response,
    and chunk_to_propositions_with_entities."""

    def setup_method(self):
        self.ext = _make_extractor()

    # --- _build_entity_aware_prompt ---

    def test_prompt_contains_entities(self):
        prompt = self.ext._build_entity_aware_prompt("Some text.", ["Alice", "Acme"])
        assert "Alice" in prompt
        assert "Acme" in prompt

    def test_prompt_contains_chunk_text(self):
        prompt = self.ext._build_entity_aware_prompt("Jean founded Acme.", ["Jean", "Acme"])
        assert "Jean founded Acme." in prompt

    def test_prompt_requests_json(self):
        prompt = self.ext._build_entity_aware_prompt("Text.", ["E1"])
        assert "JSON" in prompt or "json" in prompt.lower()
        assert "propositions" in prompt

    # --- _parse_entity_aware_response ---

    def test_parse_valid_json(self):
        resp = '{"propositions": [{"text": "Alice founded Acme.", "entities": ["Alice", "Acme"]}]}'
        result = self.ext._parse_entity_aware_response(resp)
        assert len(result) == 1
        assert result[0]["text"] == "Alice founded Acme."
        assert "Alice" in result[0]["entities"]

    def test_parse_json_with_preamble(self):
        resp = 'Sure! Here is the result:\n{"propositions": [{"text": "Prop.", "entities": []}]}'
        result = self.ext._parse_entity_aware_response(resp)
        assert len(result) == 1
        assert result[0]["text"] == "Prop."

    def test_parse_invalid_json_returns_empty(self):
        assert self.ext._parse_entity_aware_response("not json at all") == []

    def test_parse_multiple_propositions(self):
        resp = (
            '{"propositions": ['
            '{"text": "Alice founded Acme.", "entities": ["Alice", "Acme"]},'
            '{"text": "Alice leads Acme.", "entities": ["Alice", "Acme"]}'
            ']}'
        )
        result = self.ext._parse_entity_aware_response(resp)
        assert len(result) == 2

    # --- chunk_to_propositions_with_entities ---

    def test_returns_chunks_with_entity_metadata(self):
        chunk = _chunk("Alice founded Acme in 1990. She still leads it.", doc_id=3)
        json_resp = (
            '{"propositions": ['
            '{"text": "Alice founded Acme in 1990.", "entities": ["Alice", "Acme"]},'
            '{"text": "Alice leads Acme.", "entities": ["Alice", "Acme"]}'
            ']}'
        )
        with patch.object(self.ext, "_call_llm_with_prompt", return_value=json_resp):
            result = self.ext.chunk_to_propositions_with_entities(chunk, ["Alice", "Acme"])
        assert len(result) == 2
        assert result[0].content == "Alice founded Acme in 1990."
        assert "Alice" in result[0].metadata["entities"]
        assert result[0].metadata["parent_content"] == chunk.content
        assert result[0].document_id == 3

    def test_fallback_to_generic_when_no_entities(self):
        """Empty entity list → falls back to entity-free chunk_to_propositions."""
        chunk = _chunk("Some text.")
        with patch.object(self.ext, "_call_llm", return_value="Some text.") as mock_plain:
            result = self.ext.chunk_to_propositions_with_entities(chunk, [])
        mock_plain.assert_called_once()
        assert result[0].content == "Some text."

    def test_fallback_to_line_parse_on_bad_json(self):
        """If the LLM returns plain text instead of JSON, parse it line by line."""
        chunk = _chunk("Alice founded Acme. Alice leads Acme.")
        with patch.object(self.ext, "_call_llm_with_prompt",
                          return_value="Alice founded Acme.\nAlice leads Acme."):
            result = self.ext.chunk_to_propositions_with_entities(chunk, ["Alice", "Acme"])
        assert len(result) == 2
        assert result[0].content == "Alice founded Acme."

    def test_fallback_on_llm_failure(self):
        """Empty LLM response → return original chunk."""
        chunk = _chunk("Some text.")
        with patch.object(self.ext, "_call_llm_with_prompt", return_value=""):
            result = self.ext.chunk_to_propositions_with_entities(chunk, ["E1"])
        assert result == [chunk]

    def test_parent_content_in_metadata(self):
        chunk = _chunk("Alice leads Acme.")
        json_resp = '{"propositions": [{"text": "Alice leads Acme.", "entities": ["Alice"]}]}'
        with patch.object(self.ext, "_call_llm_with_prompt", return_value=json_resp):
            result = self.ext.chunk_to_propositions_with_entities(chunk, ["Alice"])
        assert result[0].metadata["parent_content"] == "Alice leads Acme."


# ---------------------------------------------------------------------------
# Integration test — real Mistral API call
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not os.getenv("MISTRAL_API_KEY"),
    reason="MISTRAL_API_KEY not set — skipping integration test",
)
def test_integration_real_api():
    """End-to-end test with actual Mistral API call."""
    print("\n" + "=" * 70)
    print("Integration test: PropositionExtractor (real API)")
    print("=" * 70)

    extractor = PropositionExtractor(model="mistral-small-latest", max_calls_per_second=0.5)

    chunks = [
        _chunk(
            "Jean de La Fontaine was a French poet born in 1621. "
            "He is best known for his Fables, which he published between 1668 and 1694. "
            "They were inspired by Aesop and Phaedrus.",
            doc_id=1,
            title="La Fontaine",
        ),
        _chunk(
            "Paris is the capital of France. It is located on the Seine river "
            "and has a population of about 2 million inhabitants.",
            doc_id=2,
            title="Paris",
        ),
    ]

    results = extractor.chunks_to_propositions(chunks)

    assert len(results) == len(chunks), "One sub-list per input chunk expected"

    for i, (chunk, props) in enumerate(zip(chunks, results), 1):
        print(f"\n--- Chunk {i}: {chunk.document_title} ---")
        print(f"Original ({len(chunk.content)} chars):\n  {chunk.content}\n")
        print(f"Propositions ({len(props)}):")
        for j, p in enumerate(props, 1):
            print(f"  {j}. {p.content}")
            # Structural checks
            assert p.document_id == chunk.document_id
            assert p.document_title == chunk.document_title
            assert p.metadata.get("parent_content") == chunk.content, \
                "parent_content must be stored in proposition metadata"
        assert len(props) >= 1

    print("\n" + "=" * 70)
    print("Integration test PASSED")
    print("=" * 70)


if __name__ == "__main__":
    # Quick manual run: python tests/test_propositions.py
    import pytest as _pytest
    _pytest.main([__file__, "-v"])
