"""Integration tests for the benchmark harness."""

from __future__ import annotations

from pathlib import Path

from farsibench.adapters.mock_adapter import MockTranscriptionAdapter, MockTranslationAdapter
from farsibench.harness.cost_tracker import CostEntry, CostTracker
from farsibench.harness.runner import (
    run_benchmark,
    run_transcription,
    run_translation,
    summarize_scores,
)
from farsibench.models import Sample, Track


def _make_samples(n: int = 3) -> list[Sample]:
    """Create mock samples for testing."""
    return [
        Sample(
            id=f"test_{i}",
            audio_path=Path(f"/tmp/test_{i}.wav"),
            farsi_text="این یک متن آزمایشی است",
            english_text="This is a test text",
            dataset="test",
            duration_seconds=1.0,
        )
        for i in range(n)
    ]


class TestCostTracker:
    def test_record_and_total(self):
        tracker = CostTracker()
        tracker.record("adapter-a", CostEntry(cost_usd=0.01, latency_ms=100))
        tracker.record("adapter-a", CostEntry(cost_usd=0.02, latency_ms=200))

        assert tracker.total_cost("adapter-a") == 0.03
        assert tracker.total_cost("unknown") == 0.0

    def test_latency_percentiles(self):
        tracker = CostTracker()
        for ms in [100, 200, 300, 400, 500]:
            tracker.record("adapter-a", CostEntry(latency_ms=ms))

        assert tracker.p50_latency("adapter-a") == 300.0
        assert tracker.p95_latency("adapter-a") == 500.0

    def test_cost_per_audio_minute(self):
        tracker = CostTracker()
        tracker.record(
            "adapter-a",
            CostEntry(cost_usd=0.10, audio_duration_seconds=60.0),
        )
        assert tracker.cost_per_audio_minute("adapter-a") == 0.10

    def test_adapter_names(self):
        tracker = CostTracker()
        tracker.record("a", CostEntry())
        tracker.record("b", CostEntry())
        assert set(tracker.adapter_names()) == {"a", "b"}


class TestRunTranscription:
    def test_with_mock_adapter(self):
        samples = _make_samples(2)
        adapters = [MockTranscriptionAdapter()]

        scores = run_transcription(samples, adapters)

        assert len(scores) == 2
        for score in scores:
            assert score.track == Track.TRANSCRIPTION
            assert score.transcription is not None
            assert score.transcription_score is not None
            assert score.adapter_name == "mock-transcriber"


class TestRunTranslation:
    def test_with_mock_adapter(self):
        samples = _make_samples(2)
        adapters = [MockTranslationAdapter()]

        scores = run_translation(samples, adapters)

        assert len(scores) == 2
        for score in scores:
            assert score.track == Track.TRANSLATION
            assert score.translation is not None
            assert score.translation_score is not None
            assert score.translation_score.bleu >= 0.0

    def test_skips_samples_without_english(self):
        samples = [
            Sample(
                id="no-english",
                audio_path=Path("/tmp/test.wav"),
                farsi_text="متن",
                english_text="",  # No English
                dataset="test",
            )
        ]
        adapters = [MockTranslationAdapter()]

        scores = run_translation(samples, adapters)
        assert len(scores) == 0


class TestSummarizeScores:
    def test_aggregation(self):
        samples = _make_samples(5)
        adapters = [MockTranscriptionAdapter()]
        scores = run_transcription(samples, adapters)

        summaries = summarize_scores(scores)
        assert len(summaries) == 1

        summary = summaries[0]
        assert summary.adapter_name == "mock-transcriber"
        assert summary.num_samples == 5
        assert summary.track == Track.TRANSCRIPTION


class TestRunBenchmark:
    def test_transcription_benchmark(self):
        samples = _make_samples(3)
        results = run_benchmark(
            samples,
            track=Track.TRANSCRIPTION,
            transcription_adapters=[MockTranscriptionAdapter()],
            dataset_name="test",
            tier=0,
        )

        assert results.dataset == "test"
        assert results.tier == 0
        assert results.track == "transcription"
        assert results.num_samples == 3
        assert len(results.scores) == 3
        assert len(results.summaries) == 1
        assert results.timestamp != ""

    def test_translation_benchmark(self):
        samples = _make_samples(2)
        results = run_benchmark(
            samples,
            track=Track.TRANSLATION,
            translation_adapters=[MockTranslationAdapter()],
            dataset_name="test",
            tier=0,
        )

        assert results.track == "translation"
        assert len(results.scores) == 2

    def test_no_adapters_raises(self):
        samples = _make_samples(1)
        try:
            run_benchmark(samples, track=Track.TRANSCRIPTION)
            assert False, "Should have raised"
        except ValueError as e:
            assert "adapter" in str(e).lower()
