"""OpenAI GPT translation adapter."""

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

# GPT-4o pricing per 1K tokens (approximate)
_COST_PER_1K_INPUT = 0.0025
_COST_PER_1K_OUTPUT = 0.01


class OpenAITranslateAdapter(TranslationAdapter):
    """GPT for Farsi-to-English translation.

    Adapted from FarsiBot's OpenAIProvider.
    """

    @property
    def info(self) -> ModelInfo:
        settings = get_settings()
        return ModelInfo(
            name=f"openai-{settings.openai_model}",
            provider="openai",
            capabilities={"translation"},
            cost_per_1k_input_tokens=_COST_PER_1K_INPUT,
            cost_per_1k_output_tokens=_COST_PER_1K_OUTPUT,
        )

    def translate(self, farsi_text: str) -> TranslationResult:
        from openai import OpenAI

        settings = get_settings()
        client = OpenAI(api_key=settings.openai_api_key)

        start = time.perf_counter()
        response = retry(
            lambda: client.chat.completions.create(
                model=settings.openai_model,
                max_tokens=4096,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": farsi_text},
                ],
            ),
            attempts=settings.http_retry_attempts,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        text = (response.choices[0].message.content or "").strip()
        usage = response.usage
        input_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        output_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
        cost = (
            input_tokens / 1000 * _COST_PER_1K_INPUT
            + output_tokens / 1000 * _COST_PER_1K_OUTPUT
        )

        return TranslationResult(
            text=text,
            model=settings.openai_model,
            latency_ms=elapsed_ms,
            cost_usd=cost,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
