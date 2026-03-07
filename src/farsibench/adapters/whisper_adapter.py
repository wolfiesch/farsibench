"""Local OpenAI Whisper adapter for transcription."""

from __future__ import annotations

import time
from pathlib import Path

from farsibench.adapters.base import TranscriptionAdapter
from farsibench.config import get_settings
from farsibench.models import ModelInfo, TranscriptionResult

_whisper_model: object | None = None
_whisper_model_size: str = ""


def _get_whisper_model(model_size: str) -> object:
    """Load Whisper model once, cache globally."""
    global _whisper_model, _whisper_model_size  # noqa: PLW0603
    if _whisper_model is not None and _whisper_model_size == model_size:
        return _whisper_model

    import whisper  # type: ignore[import-untyped]

    _whisper_model = whisper.load_model(model_size)
    _whisper_model_size = model_size
    return _whisper_model


class WhisperAdapter(TranscriptionAdapter):
    """Local OpenAI Whisper for Farsi transcription.

    Supports model sizes: tiny, base, small, medium, large, large-v3.
    Runs locally - no API key needed.
    """

    def __init__(self, model_size: str | None = None) -> None:
        self._model_size = model_size or get_settings().whisper_model_size

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name=f"whisper-{self._model_size}",
            provider="openai-whisper",
            capabilities={"transcription"},
            is_local=True,
        )

    def transcribe(self, audio_path: Path) -> TranscriptionResult:

        model = _get_whisper_model(self._model_size)

        start = time.perf_counter()
        result = model.transcribe(  # type: ignore[union-attr]
            str(audio_path),
            language="fa",
            task="transcribe",
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        return TranscriptionResult(
            text=result["text"].strip(),
            model=f"whisper-{self._model_size}",
            latency_ms=elapsed_ms,
            cost_usd=0.0,  # Local model, no cost
        )
