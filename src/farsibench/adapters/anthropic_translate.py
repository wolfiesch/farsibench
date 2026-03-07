"""Anthropic Claude translation adapter."""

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

# Claude pricing per 1K tokens (approximate, Sonnet 4.6)
_COST_PER_1K_INPUT = 0.003
_COST_PER_1K_OUTPUT = 0.015


class AnthropicTranslateAdapter(TranslationAdapter):
    """Claude for Farsi-to-English translation.

    Adapted from FarsiBot's AnthropicProvider.
    """

    @property
    def info(self) -> ModelInfo:
        settings = get_settings()
        return ModelInfo(
            name=f"claude-{settings.anthropic_model}",
            provider="anthropic",
            capabilities={"translation"},
            cost_per_1k_input_tokens=_COST_PER_1K_INPUT,
            cost_per_1k_output_tokens=_COST_PER_1K_OUTPUT,
        )

    def translate(self, farsi_text: str) -> TranslationResult:
        import anthropic

        settings = get_settings()
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

        start = time.perf_counter()
        message = retry(
            lambda: client.messages.create(
                model=settings.anthropic_model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": farsi_text}],
            ),
            attempts=settings.http_retry_attempts,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        blocks = [b.text for b in message.content if b.type == "text"]
        text = "\n".join(blocks).strip()

        input_tokens = getattr(message.usage, "input_tokens", 0)
        output_tokens = getattr(message.usage, "output_tokens", 0)
        cost = (
            input_tokens / 1000 * _COST_PER_1K_INPUT
            + output_tokens / 1000 * _COST_PER_1K_OUTPUT
        )

        return TranslationResult(
            text=text,
            model=settings.anthropic_model,
            latency_ms=elapsed_ms,
            cost_usd=cost,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
