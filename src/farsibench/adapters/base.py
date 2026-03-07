"""Abstract base classes for model adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from farsibench.models import ModelInfo, TranscriptionResult, TranslationResult


class TranscriptionAdapter(ABC):
    """Abstract base for transcription (audio -> Farsi text) adapters."""

    @property
    @abstractmethod
    def info(self) -> ModelInfo:
        """Metadata about this adapter."""
        ...

    @property
    def name(self) -> str:
        return self.info.name

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        """Transcribe an audio file to Farsi text.

        Args:
            audio_path: Path to the audio file (wav/mp3/flac).

        Returns:
            TranscriptionResult with the transcribed Farsi text.
        """
        raise NotImplementedError(f"{self.name} does not support transcription")


class TranslationAdapter(ABC):
    """Abstract base for translation (Farsi text -> English) adapters."""

    @property
    @abstractmethod
    def info(self) -> ModelInfo:
        """Metadata about this adapter."""
        ...

    @property
    def name(self) -> str:
        return self.info.name

    def translate(self, farsi_text: str) -> TranslationResult:
        """Translate Farsi text to English.

        Args:
            farsi_text: Input Farsi text.

        Returns:
            TranslationResult with the English translation.
        """
        raise NotImplementedError(f"{self.name} does not support translation")


class EndToEndAdapter(TranscriptionAdapter):
    """Abstract base for end-to-end (audio -> English) adapters.

    Can be either a true multimodal adapter (single API call) or
    a pipeline composite (transcription + translation).
    """

    def end_to_end(self, audio_path: Path) -> tuple[TranscriptionResult, TranslationResult]:
        """Process audio directly to English translation.

        Args:
            audio_path: Path to the audio file.

        Returns:
            Tuple of (TranscriptionResult, TranslationResult).
            For true multimodal adapters, transcription may be empty.
        """
        raise NotImplementedError(f"{self.name} does not support end-to-end")
