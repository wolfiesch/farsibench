"""Gemini multimodal adapter for transcription and end-to-end."""

from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path

from farsibench.adapters.base import EndToEndAdapter
from farsibench.config import get_settings
from farsibench.harness.retry import retry
from farsibench.models import (
    ModelInfo,
    TranscriptionResult,
    TranslationResult,
)

TRANSCRIBE_PROMPT = """\
Transcribe the following Farsi/Persian audio exactly as spoken.
Output ONLY the Farsi transcription text, nothing else.
Do not translate. Do not add punctuation that wasn't spoken.\
"""

END_TO_END_PROMPT = """\
Listen to this Farsi/Persian audio and translate it to English.
Output ONLY the English translation, nothing else.
Preserve the speaker's tone and intent.\
"""

# Gemini 2.5 Pro pricing (approximate per 1K tokens)
_COST_PER_1K_INPUT = 0.00125
_COST_PER_1K_OUTPUT = 0.005


def _read_audio_part(audio_path: Path) -> dict:
    """Read audio file and create a Gemini-compatible inline data part."""
    mime_type = mimetypes.guess_type(str(audio_path))[0] or "audio/wav"
    audio_bytes = audio_path.read_bytes()
    b64_data = base64.b64encode(audio_bytes).decode("utf-8")
    return {"inline_data": {"mime_type": mime_type, "data": b64_data}}


class GeminiMultimodalAdapter(EndToEndAdapter):
    """Gemini for audio transcription and end-to-end translation.

    Uses Gemini's native audio understanding for direct audio input.
    Requires GOOGLE_API_KEY.
    """

    @property
    def info(self) -> ModelInfo:
        settings = get_settings()
        return ModelInfo(
            name=f"gemini-{settings.google_model}",
            provider="google",
            capabilities={"transcription", "end_to_end"},
            cost_per_1k_input_tokens=_COST_PER_1K_INPUT,
            cost_per_1k_output_tokens=_COST_PER_1K_OUTPUT,
        )

    def _call_gemini(
        self, audio_path: Path, prompt: str,
    ) -> tuple[str, float, float]:
        """Send audio to Gemini and return (text, elapsed_ms, cost)."""
        from google import genai

        settings = get_settings()
        client = genai.Client(api_key=settings.google_api_key)

        audio_part = _read_audio_part(audio_path)
        contents = [audio_part, prompt]

        start = time.perf_counter()
        response = retry(
            lambda: client.models.generate_content(
                model=settings.google_model,
                contents=contents,
            ),
            attempts=settings.http_retry_attempts,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        text = (response.text or "").strip()
        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", 0) or 0
        output_tokens = (
            getattr(usage, "candidates_token_count", 0) or 0
        )
        cost = (
            input_tokens / 1000 * _COST_PER_1K_INPUT
            + output_tokens / 1000 * _COST_PER_1K_OUTPUT
        )

        return text, elapsed_ms, cost

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        settings = get_settings()
        text, elapsed_ms, cost = self._call_gemini(
            audio_path, TRANSCRIBE_PROMPT,
        )
        return TranscriptionResult(
            text=text,
            model=settings.google_model,
            latency_ms=elapsed_ms,
            cost_usd=cost,
        )

    def end_to_end(
        self, audio_path: Path,
    ) -> tuple[TranscriptionResult, TranslationResult]:
        settings = get_settings()

        # Transcription pass
        farsi_text, t_ms, t_cost = self._call_gemini(
            audio_path, TRANSCRIBE_PROMPT,
        )
        transcription = TranscriptionResult(
            text=farsi_text,
            model=settings.google_model,
            latency_ms=t_ms,
            cost_usd=t_cost,
        )

        # Translation pass (audio -> English directly)
        eng_text, e_ms, e_cost = self._call_gemini(
            audio_path, END_TO_END_PROMPT,
        )
        translation = TranslationResult(
            text=eng_text,
            model=settings.google_model,
            latency_ms=e_ms,
            cost_usd=e_cost,
        )

        return transcription, translation
