"""Model adapter registry with optional-import guards."""

from __future__ import annotations

from farsibench.adapters.base import EndToEndAdapter, TranscriptionAdapter, TranslationAdapter
from farsibench.adapters.mock_adapter import MockTranscriptionAdapter, MockTranslationAdapter
from farsibench.config import get_settings

# Always-available adapters
_TRANSCRIPTION_ADAPTERS: list[type[TranscriptionAdapter]] = [MockTranscriptionAdapter]
_TRANSLATION_ADAPTERS: list[type[TranslationAdapter]] = [MockTranslationAdapter]

# Whisper (local, always available if openai-whisper is installed)
try:
    from farsibench.adapters.whisper_adapter import WhisperAdapter as _WhisperAdapter
except ImportError:
    _WhisperAdapter = None  # type: ignore[assignment,misc]
else:
    _TRANSCRIPTION_ADAPTERS.append(_WhisperAdapter)

# OpenAI Whisper API
try:
    from farsibench.adapters.openai_whisper_adapter import (
        OpenAIWhisperAdapter as _OpenAIWhisperAdapter,
    )
except ImportError:
    _OpenAIWhisperAdapter = None  # type: ignore[assignment,misc]

# ElevenLabs Scribe
try:
    from farsibench.adapters.elevenlabs_adapter import ElevenLabsAdapter as _ElevenLabsAdapter
except ImportError:
    _ElevenLabsAdapter = None  # type: ignore[assignment,misc]

# Gemini Multimodal (transcription + end-to-end)
try:
    from farsibench.adapters.gemini_multimodal import (
        GeminiMultimodalAdapter as _GeminiMultimodalAdapter,
    )
except ImportError:
    _GeminiMultimodalAdapter = None  # type: ignore[assignment,misc]

# Anthropic Claude
try:
    from farsibench.adapters.anthropic_translate import (
        AnthropicTranslateAdapter as _AnthropicTranslateAdapter,
    )
except ImportError:
    _AnthropicTranslateAdapter = None  # type: ignore[assignment,misc]

# OpenAI GPT
try:
    from farsibench.adapters.openai_translate import (
        OpenAITranslateAdapter as _OpenAITranslateAdapter,
    )
except ImportError:
    _OpenAITranslateAdapter = None  # type: ignore[assignment,misc]

# Google Gemini
try:
    from farsibench.adapters.google_translate import (
        GoogleTranslateAdapter as _GoogleTranslateAdapter,
    )
except ImportError:
    _GoogleTranslateAdapter = None  # type: ignore[assignment,misc]


def get_transcription_adapters() -> list[TranscriptionAdapter]:
    """Get all available transcription adapters (filtered by API key availability)."""
    settings = get_settings()
    adapters: list[TranscriptionAdapter] = []

    # Local Whisper (always available, no key needed)
    if _WhisperAdapter is not None:
        adapters.append(_WhisperAdapter())

    # OpenAI Whisper API (needs key)
    if _OpenAIWhisperAdapter is not None and settings.openai_live:
        adapters.append(_OpenAIWhisperAdapter())

    # ElevenLabs (needs key)
    if _ElevenLabsAdapter is not None and settings.elevenlabs_live:
        adapters.append(_ElevenLabsAdapter())

    # Gemini multimodal (needs key)
    if _GeminiMultimodalAdapter is not None and settings.google_live:
        adapters.append(_GeminiMultimodalAdapter())

    # Mock always last
    adapters.append(MockTranscriptionAdapter())

    return adapters


def get_translation_adapters() -> list[TranslationAdapter]:
    """Get all available translation adapters (filtered by API key availability)."""
    settings = get_settings()
    adapters: list[TranslationAdapter] = []

    if _AnthropicTranslateAdapter is not None and settings.anthropic_live:
        adapters.append(_AnthropicTranslateAdapter())

    if _OpenAITranslateAdapter is not None and settings.openai_live:
        adapters.append(_OpenAITranslateAdapter())

    if _GoogleTranslateAdapter is not None and settings.google_live:
        adapters.append(_GoogleTranslateAdapter())

    # Mock always last
    adapters.append(MockTranslationAdapter())

    return adapters


def get_adapter_by_name(name: str) -> TranscriptionAdapter | TranslationAdapter | None:
    """Find a specific adapter by name across all registries."""
    for adapter in get_transcription_adapters() + get_translation_adapters():  # type: ignore[operator]
        if adapter.name == name:
            return adapter
    return None


__all__ = [
    "TranscriptionAdapter",
    "TranslationAdapter",
    "EndToEndAdapter",
    "MockTranscriptionAdapter",
    "MockTranslationAdapter",
    "get_transcription_adapters",
    "get_translation_adapters",
    "get_adapter_by_name",
]
