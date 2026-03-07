"""Tests for adapter interfaces and registry."""

from __future__ import annotations

from pathlib import Path

from farsibench.adapters import (
    get_adapter_by_name,
    get_transcription_adapters,
    get_translation_adapters,
)
from farsibench.adapters.base import EndToEndAdapter, TranscriptionAdapter, TranslationAdapter
from farsibench.adapters.mock_adapter import MockTranscriptionAdapter, MockTranslationAdapter


class TestMockAdapters:
    def test_mock_transcription(self, tmp_path):
        adapter = MockTranscriptionAdapter()
        assert adapter.name == "mock-transcriber"
        assert "transcription" in adapter.info.capabilities
        assert adapter.info.is_local is True

        result = adapter.transcribe(tmp_path / "test.wav")
        assert len(result.text) > 0
        assert result.cost_usd == 0.0
        assert result.latency_ms > 0

    def test_mock_translation(self):
        adapter = MockTranslationAdapter()
        assert adapter.name == "mock-translator"
        assert "translation" in adapter.info.capabilities

        result = adapter.translate("سلام دنیا")
        assert "[MOCK TRANSLATION]" in result.text
        assert result.cost_usd == 0.0

    def test_mock_end_to_end(self, tmp_path):
        adapter = MockTranscriptionAdapter()
        assert isinstance(adapter, EndToEndAdapter)

        transcription, translation = adapter.end_to_end(tmp_path / "test.wav")
        assert len(transcription.text) > 0
        assert len(translation.text) > 0


class TestAdapterRegistry:
    def test_transcription_adapters_always_include_mock(self):
        adapters = get_transcription_adapters()
        names = [a.name for a in adapters]
        assert "mock-transcriber" in names

    def test_translation_adapters_always_include_mock(self):
        adapters = get_translation_adapters()
        names = [a.name for a in adapters]
        assert "mock-translator" in names

    def test_get_adapter_by_name_found(self):
        adapter = get_adapter_by_name("mock-transcriber")
        assert adapter is not None
        assert adapter.name == "mock-transcriber"

    def test_get_adapter_by_name_not_found(self):
        adapter = get_adapter_by_name("nonexistent-adapter")
        assert adapter is None

    def test_api_adapters_excluded_without_keys(self):
        """API adapters should not appear when no API keys are set."""
        adapters = get_translation_adapters()
        api_adapters = [a for a in adapters if not a.info.is_local]
        # Without API keys in env, only mock should be present
        # (API adapters are filtered by *_live properties)
        for adapter in api_adapters:
            assert adapter.info.provider == "mock"


class TestAdapterABCs:
    def test_transcription_adapter_default_raises(self):
        """Base TranscriptionAdapter.transcribe raises NotImplementedError."""

        class MinimalAdapter(TranscriptionAdapter):
            @property
            def info(self):
                from farsibench.models import ModelInfo

                return ModelInfo(name="test", provider="test")

        adapter = MinimalAdapter()
        try:
            adapter.transcribe(Path("/fake.wav"))
            assert False, "Should have raised"
        except NotImplementedError:
            pass

    def test_translation_adapter_default_raises(self):
        """Base TranslationAdapter.translate raises NotImplementedError."""

        class MinimalAdapter(TranslationAdapter):
            @property
            def info(self):
                from farsibench.models import ModelInfo

                return ModelInfo(name="test", provider="test")

        adapter = MinimalAdapter()
        try:
            adapter.translate("test")
            assert False, "Should have raised"
        except NotImplementedError:
            pass
