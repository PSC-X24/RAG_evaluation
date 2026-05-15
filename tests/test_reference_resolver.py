from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.components.augmentation.reference_resolver.reference_resolver import (
    _SEP,
    ReferenceResolver,
)

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _make_pred(spans: list[list[tuple[int, int]]], strs: list[list[str]]) -> MagicMock:
    """Return a CorefResult-like mock for the given cluster spans and strings."""
    mock = MagicMock()
    mock.get_clusters.side_effect = lambda as_strings=True: strs if as_strings else spans
    return mock


def _resolver() -> tuple[ReferenceResolver, MagicMock]:
    """Return a ReferenceResolver with a pre-injected mock model (no download needed)."""
    r = ReferenceResolver()
    r._model = MagicMock()
    return r, r._model


# ------------------------------------------------------------------
# Helper method tests
# ------------------------------------------------------------------


def test_is_replaceable_pronoun():
    r = ReferenceResolver()
    for pronoun in ("he", "She", "THEY", "it", "this", "who"):
        assert r._is_replaceable_pronoun(pronoun), pronoun
    for word in ("his", "her", "its", "their", "Alice", "package"):
        assert not r._is_replaceable_pronoun(word), word


def test_has_pronouns_only_triggers_on_replaceable():
    r = ReferenceResolver()
    assert r._has_pronouns_or_references("He went to the store.")
    assert r._has_pronouns_or_references("She runs.")
    # Possessives alone must NOT trigger the guard — no model load needed
    assert not r._has_pronouns_or_references("his book")
    assert not r._has_pronouns_or_references("Alice went to the store.")
    assert not r._has_pronouns_or_references("The package is fast.")


def test_trim_context_keeps_last_n_sentences():
    r = ReferenceResolver(context_max_sentences=3)
    ctx = "One. Two. Three. Four. Five."
    trimmed = r._trim_context(ctx)
    assert "Three." in trimmed
    assert "One." not in trimmed
    assert "Five." in trimmed


def test_trim_context_fewer_sentences_than_max():
    r = ReferenceResolver(context_max_sentences=10)
    ctx = "Only one sentence here."
    assert r._trim_context(ctx) == ctx.strip()


# ------------------------------------------------------------------
# resolve_references — guard cases
# ------------------------------------------------------------------


def test_resolve_empty_text_never_loads_model():
    r = ReferenceResolver()
    assert r.resolve_references("") == ""
    assert r.resolve_references("   ") == "   "
    assert r._model is None


def test_resolve_no_pronouns_never_loads_model():
    r = ReferenceResolver()
    text = "Alice went to the store. Alice bought milk."
    assert r.resolve_references(text) == text
    assert r._model is None


# ------------------------------------------------------------------
# resolve_references — resolution logic
# ------------------------------------------------------------------


def test_resolve_replaces_subject_pronoun():
    r, mock_model = _resolver()
    text = "Alice runs. She wins."
    # "Alice"=(0,5), "She"=(12,15)
    mock_model.predict.return_value = [_make_pred([[(0, 5), (12, 15)]], [["Alice", "She"]])]
    result = r.resolve_references(text)
    assert "She" not in result
    assert "Alice" in result


def test_resolve_possessive_not_replaced():
    r, mock_model = _resolver()
    text = "Alice lost her keys."
    # cluster: "Alice"=(0,5), "her"=(11,14) — "her" is possessive, must NOT be replaced
    mock_model.predict.return_value = [_make_pred([[(0, 5), (11, 14)]], [["Alice", "her"]])]
    result = r.resolve_references(text)
    assert "her" in result


def test_resolve_capitalizes_sentence_initial_pronoun():
    r, mock_model = _resolver()
    # canonical "alice" is lower-case; "He" is sentence-initial → replacement should be "Alice"
    text = "He runs. alice is here."
    mock_model.predict.return_value = [_make_pred([[(0, 2), (9, 14)]], [["He", "alice"]])]
    result = r.resolve_references(text)
    # The replacement for sentence-initial "He" must start with uppercase
    assert result[0].isupper()


def test_resolve_all_pronoun_cluster_skipped():
    r, mock_model = _resolver()
    text = "He saw it."
    # cluster has only pronouns — nothing to resolve to, text unchanged
    mock_model.predict.return_value = [_make_pred([[(0, 2), (7, 9)]], [["He", "it"]])]
    result = r.resolve_references(text)
    assert result == text


def test_resolve_model_error_returns_original():
    r, mock_model = _resolver()
    text = "He went to the store."
    mock_model.predict.side_effect = RuntimeError("model error")
    assert r.resolve_references(text) == text


# ------------------------------------------------------------------
# resolve_references — context handling
# ------------------------------------------------------------------


def test_resolve_with_context_strips_context_from_result():
    r, mock_model = _resolver()
    context = "Bob arrived."
    text = "He wrote the code."
    combined = context + _SEP + text
    he_start = combined.index("He")
    mock_model.predict.return_value = [
        _make_pred([[(0, 3), (he_start, he_start + 2)]], [["Bob", "He"]])
    ]
    result = r.resolve_references(text, context=context)
    assert _SEP not in result
    assert context not in result
    assert "Bob" in result


def test_context_is_trimmed_before_predict():
    r, mock_model = _resolver()
    long_ctx = ". ".join(f"Sentence {i}" for i in range(10)) + "."
    text = "He arrived."
    mock_model.predict.return_value = [_make_pred([[]], [[]])]
    r.resolve_references(text, context=long_ctx)
    passed = mock_model.predict.call_args.kwargs["texts"][0]
    assert "Sentence 0." not in passed
    assert "Sentence 9." in passed


# ------------------------------------------------------------------
# resolve_references_batch
# ------------------------------------------------------------------


def test_batch_basic_resolves_all_texts():
    r, mock_model = _resolver()
    texts = ["Alice runs. She wins.", "Bob left. He is proud."]
    # "Alice"=(0,5), "She"=(12,15) | "Bob"=(0,3), "He"=(10,12)
    mock_model.predict.return_value = [
        _make_pred([[(0, 5), (12, 15)]], [["Alice", "She"]]),
        _make_pred([[(0, 3), (10, 12)]], [["Bob", "He"]]),
    ]
    results = r.resolve_references_batch(texts)
    assert len(results) == 2
    assert "She" not in results[0]
    assert "He" not in results[1]


def test_batch_preserves_order_and_length():
    r, mock_model = _resolver()
    texts = ["Alice runs. She wins.", "No pronouns here.", "He is late."]
    mock_model.predict.return_value = [
        _make_pred([[(0, 5), (12, 15)]], [["Alice", "She"]]),
        _make_pred([[]], [[]]),
    ]
    results = r.resolve_references_batch(texts)
    assert len(results) == 3
    assert results[1] == "No pronouns here."  # skipped — unchanged


def test_batch_with_context_uses_sep_split():
    r, mock_model = _resolver()
    texts = ["He is here.", "The cat sleeps."]
    contexts = ["Bob arrived.", None]
    mock_model.predict.return_value = [_make_pred([[]], [[]])]
    results = r.resolve_references_batch(texts, contexts)
    assert len(results) == 2
    assert results[1] == "The cat sleeps."  # no pronouns → original
    called_texts = mock_model.predict.call_args.kwargs["texts"]
    assert any(_SEP in t for t in called_texts)


def test_batch_with_context_sep_extraction_with_real_replacement():
    r, mock_model = _resolver()
    context = "Bob works here."
    text = "He wrote the report."
    combined = context + _SEP + text
    # Span for "Bob" in combined, and "He" in combined
    bob_start, bob_end = 0, 3
    he_start = combined.index("He")
    mock_model.predict.return_value = [
        _make_pred([[(bob_start, bob_end), (he_start, he_start + 2)]], [["Bob", "He"]])
    ]
    results = r.resolve_references_batch([text], [context])
    assert len(results) == 1
    assert _SEP not in results[0]
    assert context not in results[0]
    assert "Bob" in results[0]


def test_batch_skips_all_no_pronoun_texts():
    r, mock_model = _resolver()
    texts = ["Alice runs.", "Bob builds.", "The machine works."]
    results = r.resolve_references_batch(texts)
    mock_model.predict.assert_not_called()
    assert results == texts


def test_batch_returns_originals_on_predict_error():
    r, mock_model = _resolver()
    texts = ["He is here.", "She is there."]
    mock_model.predict.side_effect = RuntimeError("GPU OOM")
    results = r.resolve_references_batch(texts)
    assert results == texts


def test_batch_returns_original_for_malformed_pred():
    r, mock_model = _resolver()
    texts = ["He runs.", "She walks."]
    bad_pred = MagicMock()
    bad_pred.get_clusters.side_effect = ValueError("malformed")
    good_pred = _make_pred([[(0, 3), (4, 8)]], [["Bob", "She"]])  # arbitrary
    # First pred raises, second is fine
    mock_model.predict.return_value = [bad_pred, good_pred]
    results = r.resolve_references_batch(texts)
    assert results[0] == "He runs."  # fallback to original
    assert len(results) == 2


def test_batch_contexts_length_mismatch_raises():
    r, mock_model = _resolver()
    with pytest.raises(ValueError):
        r.resolve_references_batch(["He runs.", "She walks."], contexts=["ctx"])


# ------------------------------------------------------------------
# Lazy loading
# ------------------------------------------------------------------


def test_lazy_load_triggers_on_first_call():
    with patch("fastcoref.FCoref") as mock_cls:
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance
        mock_instance.predict.return_value = [_make_pred([[]], [[]])]

        r = ReferenceResolver(device="cpu")
        assert r._model is None

        r.resolve_references("He went to the store.")

        assert r._model is not None
        mock_cls.assert_called_once_with(device="cpu")


def test_lazy_load_not_triggered_without_pronouns():
    with patch("fastcoref.FCoref") as mock_cls:
        r = ReferenceResolver()
        r.resolve_references("Alice went to the store.")
        mock_cls.assert_not_called()
        assert r._model is None
