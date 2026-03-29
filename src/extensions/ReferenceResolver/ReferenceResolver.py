"""Reference resolver for ambiguous pronouns and implicit references.

Rewrites text to replace pronouns and implicit references (he, she, it, they,
this, that, etc.) with explicit entity names so that text becomes fully
context-independent.
"""

from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from mistralai import Mistral

from src.classes import RateLimiter

load_dotenv()
_DEFAULT_API_KEY = os.getenv("MISTRAL_API_KEY")
assert _DEFAULT_API_KEY, "MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file."


class ReferenceResolver:
    """Resolves pronouns and implicit references in text to explicit entities.

    Transforms input text so that all pronouns and implicit references
    (he, she, it, they, this, that, etc.) are replaced with the explicit
    names or noun phrases they refer to. The output is fully context-independent
    and suitable for downstream processing by entity extractors and
    proposition decomposers.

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
