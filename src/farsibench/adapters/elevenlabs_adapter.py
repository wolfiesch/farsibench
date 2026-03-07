"""ElevenLabs Scribe API transcription adapter."""

from __future__ import annotations

import time
from pathlib import Path

import httpx

from farsibench.adapters.base import TranscriptionAdapter
from farsibench.config import get_settings
from farsibench.harness.retry import retry
from farsibench.models import ModelInfo, TranscriptionResult

SCRIBE_URL = "https://api.elevenlabs.io/v1/speech-to-text"


class ElevenLabsAdapter(TranscriptionAdapter):
    """ElevenLabs Scribe v2 for Farsi transcription.

    Adapted from FarsiBot's transcriber.py. Requires ELEVENLABS_API_KEY.
    """

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name="elevenlabs-scribe",
            provider="elevenlabs",
            capabilities={"transcription"},
            cost_per_audio_minute=0.01,  # Approximate
        )

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        settings = get_settings()

        def _call() -> dict:
            with open(audio_path, "rb") as f:
                response = httpx.post(
                    SCRIBE_URL,
                    headers={"xi-api-key": settings.elevenlabs_api_key},
                    files={"file": ("audio.wav", f, "application/octet-stream")},
                    data={"model_id": "scribe_v2", "language_code": "fa"},
                    timeout=120.0,
                )
            response.raise_for_status()
            return response.json()

        start = time.perf_counter()
        data = retry(_call, attempts=settings.http_retry_attempts)
        elapsed_ms = (time.perf_counter() - start) * 1000

        text = data.get("text", "").strip()
        audio_duration = float(data.get("audio_duration", 0.0))
        cost = audio_duration / 60.0 * self.info.cost_per_audio_minute

        return TranscriptionResult(
            text=text,
            model="scribe_v2",
            latency_ms=elapsed_ms,
            cost_usd=cost,
            audio_duration_seconds=audio_duration,
        )
