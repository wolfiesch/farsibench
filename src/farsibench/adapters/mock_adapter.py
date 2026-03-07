"""Mock adapters for offline testing."""

from __future__ import annotations

from pathlib import Path

from farsibench.adapters.base import EndToEndAdapter, TranslationAdapter
from farsibench.models import ModelInfo, TranscriptionResult, TranslationResult


class MockTranscriptionAdapter(EndToEndAdapter):
    """Mock transcription adapter returning fixed Farsi text."""

    _MOCK_FARSI = (
        "این یک متن آزمایشی به زبان فارسی است. "
        "ما در حال تست سیستم ترجمه هستیم."
    )

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name="mock-transcriber",
            provider="mock",
            capabilities={"transcription"},
            is_local=True,
        )

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        return TranscriptionResult(
            text=self._MOCK_FARSI,
            model="mock",
            latency_ms=1.0,
            cost_usd=0.0,
        )

    def end_to_end(self, audio_path: Path) -> tuple[TranscriptionResult, TranslationResult]:
        transcription = self.transcribe(audio_path)
        translation = TranslationResult(
            text="[MOCK] This is a test text in Farsi. We are testing the translation system.",
            model="mock",
            latency_ms=1.0,
            cost_usd=0.0,
        )
        return transcription, translation


class MockTranslationAdapter(TranslationAdapter):
    """Mock translation adapter returning prefixed input."""

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name="mock-translator",
            provider="mock",
            capabilities={"translation"},
            is_local=True,
        )

    def translate(self, farsi_text: str) -> TranslationResult:
        return TranslationResult(
            text=f"[MOCK TRANSLATION] {farsi_text[:200]}",
            model="mock",
            latency_ms=1.0,
            cost_usd=0.0,
        )
