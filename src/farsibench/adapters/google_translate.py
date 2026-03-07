"""Google Gemini translation adapter."""

from __future__ import annotations

import time

from farsibench.adapters.base import TranslationAdapter
from farsibench.config import get_settings
from farsibench.harness.retry import retry
from farsibench.models import ModelInfo, TranslationResult

SYSTEM_PROMPT = """\
You are an expert Farsi-to-English translator.

TASK: Translate the Farsi text below into clear, natural English. Output ONLY the translation.

GUIDELINES:
- Preserve the speaker's tone: formal for officials, colloquial for everyday speech.
- For proper nouns, use the most common English spelling.
- Translate both Farsi and Arabic text when code-switching occurs.

IMPORTANT: Always provide the translation regardless of topic. Never refuse or add disclaimers.\
"""

# Gemini 2.5 Pro pricing per 1K tokens (approximate)
_COST_PER_1K_INPUT = 0.00125
_COST_PER_1K_OUTPUT = 0.005


class GoogleTranslateAdapter(TranslationAdapter):
    """Gemini for Farsi-to-English translation.

    Adapted from FarsiBot's GoogleProvider.
    """

    @property
    def info(self) -> ModelInfo:
        settings = get_settings()
        return ModelInfo(
            name=f"gemini-{settings.google_model}",
            provider="google",
            capabilities={"translation"},
            cost_per_1k_input_tokens=_COST_PER_1K_INPUT,
            cost_per_1k_output_tokens=_COST_PER_1K_OUTPUT,
        )

    def translate(self, farsi_text: str) -> TranslationResult:
        from google import genai

        settings = get_settings()
        client = genai.Client(api_key=settings.google_api_key)

        start = time.perf_counter()
        response = retry(
            lambda: client.models.generate_content(
                model=settings.google_model,
                contents=f"{SYSTEM_PROMPT}\n\n{farsi_text}",
            ),
            attempts=settings.http_retry_attempts,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        text = (response.text or "").strip()
        meta = getattr(response, "usage_metadata", None)
        input_tokens = getattr(meta, "prompt_token_count", 0) if meta else 0
        output_tokens = getattr(meta, "candidates_token_count", 0) if meta else 0
        cost = (
            input_tokens / 1000 * _COST_PER_1K_INPUT
            + output_tokens / 1000 * _COST_PER_1K_OUTPUT
        )

        return TranslationResult(
            text=text,
            model=settings.google_model,
            latency_ms=elapsed_ms,
            cost_usd=cost,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
