"""OpenAI Whisper API transcription adapter."""

from __future__ import annotations

import time
from pathlib import Path

from farsibench.adapters.base import TranscriptionAdapter
from farsibench.config import get_settings
from farsibench.harness.retry import retry
from farsibench.models import ModelInfo, TranscriptionResult

# OpenAI Whisper API pricing: $0.006 per minute
_COST_PER_MINUTE = 0.006


class OpenAIWhisperAdapter(TranscriptionAdapter):
    """OpenAI Whisper API for Farsi transcription.

    Uses the cloud-hosted whisper-1 model via the OpenAI API.
    Requires OPENAI_API_KEY.
    """

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name="openai-whisper-api",
            provider="openai",
            capabilities={"transcription"},
            cost_per_audio_minute=_COST_PER_MINUTE,
        )

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        from openai import OpenAI

        settings = get_settings()
        client = OpenAI(api_key=settings.openai_api_key)

        start = time.perf_counter()

        def _call() -> object:
            with open(audio_path, "rb") as f:
                return client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    language="fa",
                    response_format="verbose_json",
                )

        response = retry(_call, attempts=settings.http_retry_attempts)
        elapsed_ms = (time.perf_counter() - start) * 1000

        text = getattr(response, "text", "").strip()
        duration = getattr(response, "duration", 0.0) or 0.0
        cost = float(duration) / 60.0 * _COST_PER_MINUTE

        return TranscriptionResult(
            text=text,
            model="whisper-1",
            latency_ms=elapsed_ms,
            cost_usd=cost,
            audio_duration_seconds=float(duration),
        )
