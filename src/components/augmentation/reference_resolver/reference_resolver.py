"""Reference resolver using fastcoref for neural coreference resolution.

Rewrites text to replace pronouns and implicit references (he, she, it, they,
this, that, etc.) with explicit entity names so that text becomes fully
context-independent.
"""

from __future__ import annotations

import re

from tqdm import tqdm

_SEP = "\x00COREF_SEP\x00"

# Subject/object pronouns that will be replaced with the canonical entity mention.
_REPLACEABLE_PRONOUNS: frozenset[str] = frozenset({
    "he", "she", "it", "they", "them", "him",
    "i", "me", "we", "us",
    "this", "that", "these", "those",
    "who", "whom", "which",
    "himself", "herself", "itself", "themselves", "myself", "yourself", "ourselves",
})

# Possessives are excluded from replacement to avoid grammar errors
# ("Alice lost her keys" → "Alice lost Alice keys" is wrong).
_POSSESSIVE_PRONOUNS: frozenset[str] = frozenset({
    "his", "her", "its", "their", "our", "my", "mine", "your", "yours", "ours", "theirs",
})

_REPLACEABLE_PRONOUN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(p) for p in sorted(_REPLACEABLE_PRONOUNS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


class ReferenceResolver:
    """Resolves pronouns and implicit references in text to explicit entities using fastcoref.

    Transforms input text so that all subject/object pronouns and demonstratives
    (he, she, it, they, this, that, etc.) are replaced with the explicit names or
    noun phrases they refer to. Possessive pronouns (his, her, its, their, …) are
    intentionally left unchanged to avoid grammatical errors.

    The fastcoref model is loaded lazily on first use to keep construction cheap.

    Args:
        model_architecture: "FCoref" (fast, default) or "LingMessCoref" (higher accuracy).
        device: PyTorch device string — "cpu", "cuda:0", etc.
        max_tokens_in_batch: Controls memory/speed tradeoff passed to fastcoref.
        context_max_sentences: Max trailing sentences to keep from preceding-page context
            before prepending to the current text (enhancement A).
    """

    def __init__(
        self,
        model_architecture: str = "FCoref",
        device: str = "cpu",
        max_tokens_in_batch: int = 10000,
        context_max_sentences: int = 5,
    ) -> None:
        self._model_architecture = model_architecture
        self._device = device
        self.max_tokens_in_batch = max_tokens_in_batch
        self.context_max_sentences = context_max_sentences
        self._model = None  # loaded lazily on first call to _ensure_model_loaded()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _ensure_model_loaded(self) -> None:
        if self._model is None:
            from fastcoref import FCoref, LingMessCoref  # noqa: PLC0415

            cls = LingMessCoref if self._model_architecture == "LingMessCoref" else FCoref
            self._model = cls(device=self._device)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _has_pronouns_or_references(self, text: str) -> bool:
        return bool(_REPLACEABLE_PRONOUN_PATTERN.search(text))

    def _is_replaceable_pronoun(self, text: str) -> bool:
        return text.lower().strip() in _REPLACEABLE_PRONOUNS

    def _trim_context(self, context: str) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", context.strip())
        return " ".join(sentences[-self.context_max_sentences :])

    def _resolve_text_from_prediction(self, text: str, pred: object) -> str:
        clusters_spans = pred.get_clusters(as_strings=False)
        clusters_strs = pred.get_clusters(as_strings=True)

        replacements: list[tuple[int, int, str]] = []

        for spans, strs in zip(clusters_spans, clusters_strs):
            non_pronouns = [(s, m) for s, m in zip(spans, strs) if not self._is_replaceable_pronoun(m)]
            if not non_pronouns:
                continue
            canonical = max(non_pronouns, key=lambda x: len(x[1]))[1]

            for span, mention in zip(spans, strs):
                if self._is_replaceable_pronoun(mention):
                    replacement = canonical
                    if mention and mention[0].isupper():
                        replacement = replacement[0].upper() + replacement[1:]
                    replacements.append((span[0], span[1], replacement))

        if not replacements:
            return text

        replacements.sort(key=lambda x: x[0], reverse=True)
        result = text
        for start, end, replacement in replacements:
            result = result[:start] + replacement + result[end:]

        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve_references(self, text: str, context: str | None = None) -> str:
        """Resolve pronouns and implicit references in a single text.

        On error or when no pronouns are found, returns the original text unchanged.

        Args:
            text: Input text to resolve.
            context: Optional surrounding context to aid cross-boundary resolution.
                Only the last ``context_max_sentences`` sentences are used.

        Returns:
            Resolved text, or the original if resolution fails.
        """
        if not text or not text.strip():
            return text

        if not self._has_pronouns_or_references(text):
            return text

        self._ensure_model_loaded()

        has_sep = False
        if context and context.strip():
            input_text = self._trim_context(context) + _SEP + text
            has_sep = True
        else:
            input_text = text

        try:
            preds = self._model.predict(texts=[input_text], max_tokens_in_batch=self.max_tokens_in_batch)
            resolved = self._resolve_text_from_prediction(input_text, preds[0])
            if has_sep:
                parts = resolved.split(_SEP, 1)
                if len(parts) > 1:
                    return parts[1]
                print("ReferenceResolver: context separator lost during resolution, returning original text.")
                return text
            return resolved
        except Exception as exc:
            print(f"ReferenceResolver failed: {exc}")
            return text

    def resolve_references_batch(
        self,
        texts: list[str],
        contexts: list[str | None] | None = None,
    ) -> list[str]:
        """Resolve pronouns and references in multiple texts via a single fastcoref call.

        Texts containing no pronouns are skipped. On any failure, originals are
        returned unchanged — this method never raises.

        Args:
            texts: List of text chunks to resolve.
            contexts: Context strings parallel to texts (None per chunk = no context).
                Only the last ``context_max_sentences`` sentences of each context are used.

        Returns:
            List of resolved texts, same length and order as input.
        """
        if not texts:
            return []

        if contexts is None:
            contexts = [None] * len(texts)
        elif len(contexts) != len(texts):
            raise ValueError(f"contexts length ({len(contexts)}) must match texts length ({len(texts)})")

        result = list(texts)

        resolve_indices = [i for i, t in enumerate(texts) if self._has_pronouns_or_references(t)]
        if not resolve_indices:
            return result

        self._ensure_model_loaded()

        inputs: list[str] = []
        has_seps: list[bool] = []
        for i in resolve_indices:
            ctx = contexts[i]
            if ctx and ctx.strip():
                inputs.append(self._trim_context(ctx) + _SEP + texts[i])
                has_seps.append(True)
            else:
                inputs.append(texts[i])
                has_seps.append(False)

        try:
            with tqdm(total=len(inputs), desc="Resolving references", unit="text") as pbar:
                preds = self._model.predict(texts=inputs, max_tokens_in_batch=self.max_tokens_in_batch)
                pbar.update(len(inputs))
        except Exception as exc:
            print(f"ReferenceResolver.predict() failed: {exc}")
            return result

        for j, (pred, orig_idx, has_sep) in enumerate(zip(preds, resolve_indices, has_seps)):
            try:
                resolved = self._resolve_text_from_prediction(inputs[j], pred)
                if has_sep:
                    parts = resolved.split(_SEP, 1)
                    if len(parts) > 1:
                        result[orig_idx] = parts[1]
                    else:
                        print(f"ReferenceResolver: context separator lost at index {orig_idx}, keeping original.")
                        result[orig_idx] = texts[orig_idx]
                else:
                    result[orig_idx] = resolved
            except Exception as exc:
                print(f"ReferenceResolver: failed to resolve text at index {orig_idx}: {exc}")

        return result
