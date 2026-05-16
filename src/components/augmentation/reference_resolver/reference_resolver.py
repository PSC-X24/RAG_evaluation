"""Reference resolver using fastcoref for neural coreference resolution.

Rewrites text to replace pronouns and implicit references (he, she, it, they,
this, that, etc.) with explicit entity names so that text becomes fully
context-independent.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from src.components.inference.llm_client import get_llm_client
from src.utils.inference import RateLimiter

_SEP = "\x00COREF_SEP\x00"

# Subject/object pronouns that will be replaced with the canonical entity mention.
_REPLACEABLE_PRONOUNS: frozenset[str] = frozenset(
    {
        "he",
        "she",
        "it",
        "they",
        "them",
        "him",
        "i",
        "me",
        "we",
        "us",
        "this",
        "that",
        "these",
        "those",
        "who",
        "whom",
        "which",
        "himself",
        "herself",
        "itself",
        "themselves",
        "myself",
        "yourself",
        "ourselves",
    }
)

# Possessives are excluded from replacement to avoid grammar errors
# ("Alice lost her keys" → "Alice lost Alice keys" is wrong).
_POSSESSIVE_PRONOUNS: frozenset[str] = frozenset(
    {
        "his",
        "her",
        "its",
        "their",
        "our",
        "my",
        "mine",
        "your",
        "yours",
        "ours",
        "theirs",
    }
)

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
        api_key: str | None = None,
        model: str = "mistral-small-latest",
        max_retries: int = 3,
        max_calls_per_second: float = 0.5,
        use_llm: bool = False,
        model_architecture: str = "FCoref",
        device: str = "cpu",
        max_tokens_in_batch: int = 10000,
        context_max_sentences: int = 5,
    ) -> None:
        _ = api_key
        self.client = get_llm_client() if use_llm else None
        self.model = model
        self.max_retries = max_retries
        self.rate_limiter = RateLimiter(max_calls_per_second=max_calls_per_second)
        self.use_llm = use_llm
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

    def _build_prompt(self, text: str, context: str | None = None) -> str:
        """Build prompt for resolving references in a single chunk."""
        if context and context.strip():
            context_text = self._trim_context(context)
            context_block = f"Context:\n{context_text}\n\n"
        else:
            context_block = ""
        return (
            "Rewrite the text by replacing pronouns and implicit references with explicit entity names. "
            "Keep the meaning identical. Output ONLY the rewritten text.\n\n"
            f"{context_block}"
            f"Text:\n{text}\n\n"
            "Rewritten:"
        )

    def _build_batch_prompt(self, texts: list[str], contexts: list[str | None] | None = None) -> str:
        """Build prompt for resolving references for multiple chunks."""
        batch_prompt = (
            "Resolve pronouns and implicit references in each chunk below by replacing them with explicit "
            "entity names. Keep the meaning identical.\n"
            "Rules:\n"
            "  1. Output EXACTLY one resolved line per chunk.\n"
            "  2. Use numbered lines: '1. ...', '2. ...', etc.\n"
            "  3. Do not add explanations or extra text.\n\n"
        )

        if contexts is None:
            contexts = [None] * len(texts)
        for i, (text, context) in enumerate(zip(texts, contexts), 1):
            batch_prompt += f"[Chunk {i}]\n"
            if context and context.strip():
                batch_prompt += f"Context: {self._trim_context(context)}\n"
            batch_prompt += f"Text: {text}\n\n"

        batch_prompt += "Resolved chunks (numbered lines):\n"
        return batch_prompt

    def _normalize_single_response(self, response: str, fallback: str) -> str:
        if not response:
            return fallback
        lines = [line.strip() for line in response.splitlines() if line.strip()]
        if not lines:
            return fallback
        cleaned_lines = [re.sub(r"^\s*\d+[.)]\s*", "", line).strip() for line in lines]
        cleaned = " ".join([line for line in cleaned_lines if line])
        return cleaned or fallback

    def _parse_batch_response(self, response: str, expected_count: int) -> tuple[list[str | None] | None, list[int]]:
        """Parse numbered batch output into a list aligned to expected_count."""
        if not response or not response.strip():
            return (None, [])

        results: list[str | None] = [None] * expected_count
        for line in response.splitlines():
            match = re.match(r"^\s*(\d+)[.)]\s*(.+)$", line.strip())
            if not match:
                continue
            idx = int(match.group(1)) - 1
            if 0 <= idx < expected_count:
                results[idx] = match.group(2).strip()

        success_indices = [i for i, value in enumerate(results) if value]
        if not success_indices:
            return (None, [])
        return (results, success_indices)

    def _call_llm_with_prompt(self, messages: list[dict], apply_rate_limit: bool = True) -> str:
        for attempt in range(1, self.max_retries + 1):
            if apply_rate_limit:
                self.rate_limiter.wait_if_needed()
            try:
                if self.client is None:
                    return ""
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

    def _resolve_single_llm(self, text: str, context: str | None = None, apply_rate_limit: bool = True) -> str:
        prompt = self._build_prompt(text, context)
        raw = self._call_llm_with_prompt([{"role": "user", "content": prompt}], apply_rate_limit=apply_rate_limit)
        return self._normalize_single_response(raw, text)

    def _estimate_batch_tokens(self, texts: list[str]) -> int:
        tokens = sum(len(text.split()) * 1.3 for text in texts)
        tokens += len(texts) * 80
        return int(tokens)

    def _calculate_max_batch_size(
        self,
        texts: list[str],
        context_window: int = 32000,
        safety_buffer: int | None = None,
    ) -> int:
        if not texts:
            return 1

        available_tokens = context_window - (safety_buffer or 2000)
        avg_chunk_tokens = self._estimate_batch_tokens(texts[:1])

        max_batch = max(1, available_tokens // avg_chunk_tokens)
        max_batch = min(max_batch, len(texts))

        if safety_buffer is None:
            dynamic_buffer = 500 + (max_batch * 200)
            available_tokens = context_window - dynamic_buffer
            max_batch = max(1, available_tokens // avg_chunk_tokens)
            max_batch = min(max_batch, len(texts))

        return max_batch

    def _resolve_batch_llm(
        self,
        batch_texts: list[str],
        batch_contexts: list[str | None] | None = None,
        apply_rate_limit: bool = True,
    ) -> list[str]:
        if batch_contexts is None:
            batch_contexts = [None] * len(batch_texts)

        prompt = self._build_batch_prompt(batch_texts, batch_contexts)
        raw = self._call_llm_with_prompt([{"role": "user", "content": prompt}], apply_rate_limit=apply_rate_limit)

        if not raw:
            return [
                self._resolve_single_llm(text, context, apply_rate_limit=apply_rate_limit)
                for text, context in zip(batch_texts, batch_contexts)
            ]

        parsed, success_indices = self._parse_batch_response(raw, len(batch_texts))
        if parsed is None:
            return [
                self._resolve_single_llm(text, context, apply_rate_limit=apply_rate_limit)
                for text, context in zip(batch_texts, batch_contexts)
            ]

        success_rate = len(success_indices) / len(batch_texts)
        missing_indices = [i for i, value in enumerate(parsed) if not value]

        if success_rate < 0.6:
            return [
                self._resolve_single_llm(text, context, apply_rate_limit=apply_rate_limit)
                for text, context in zip(batch_texts, batch_contexts)
            ]

        if missing_indices and success_rate < 0.8:
            for idx in missing_indices:
                parsed[idx] = self._resolve_single_llm(
                    batch_texts[idx],
                    batch_contexts[idx],
                    apply_rate_limit=apply_rate_limit,
                )

        return [parsed[i] if parsed[i] else batch_texts[i] for i in range(len(batch_texts))]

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

        if self.use_llm:
            return self._resolve_single_llm(text, context)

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
        *,
        batch_size: int = 5,
        use_parallel: bool = True,
        max_workers: int = 5,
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
        if self.use_llm:
            if contexts is None:
                contexts = [None] * len(texts)
            elif len(contexts) != len(texts):
                raise ValueError(f"contexts length ({len(contexts)}) must match texts length ({len(texts)})")

            if not texts:
                return []

            result_all: list[str] = [""] * len(texts)
            batches: list[tuple[list[str], list[str | None], int]] = []

            for batch_start in range(0, len(texts), batch_size):
                batch_end = min(batch_start + batch_size, len(texts))
                batch_texts = texts[batch_start:batch_end]
                batch_contexts = contexts[batch_start:batch_end]

                actual_batch_size = self._calculate_max_batch_size(batch_texts)
                if actual_batch_size < len(batch_texts):
                    resolved = self.resolve_references_batch(
                        batch_texts,
                        batch_contexts,
                        batch_size=actual_batch_size,
                        use_parallel=use_parallel,
                        max_workers=max_workers,
                    )
                    for i, resolved_text in enumerate(resolved):
                        result_all[batch_start + i] = resolved_text
                    continue

                batches.append((batch_texts, batch_contexts, batch_start))

            if use_parallel and len(batches) > 1:
                self.rate_limiter.wait_for_batch(len(batches))
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_batch = {
                        executor.submit(
                            self._resolve_batch_llm,
                            batch_texts,
                            batch_contexts,
                            False,
                        ): (batch_texts, batch_contexts, batch_start)
                        for batch_texts, batch_contexts, batch_start in batches
                    }
                    for future in as_completed(future_to_batch):
                        batch_texts, batch_contexts, batch_start = future_to_batch[future]
                        try:
                            resolved_batch = future.result()
                        except Exception as exc:
                            print(f"ReferenceResolver batch failed: {exc}")
                            resolved_batch = [
                                self._resolve_single_llm(text, context, apply_rate_limit=False)
                                for text, context in zip(batch_texts, batch_contexts)
                            ]
                        for i, resolved_text in enumerate(resolved_batch):
                            result_all[batch_start + i] = resolved_text
            else:
                for batch_texts, batch_contexts, batch_start in batches:
                    resolved_batch = self._resolve_batch_llm(batch_texts, batch_contexts, True)
                    for i, resolved_text in enumerate(resolved_batch):
                        result_all[batch_start + i] = resolved_text

            return result_all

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
