"""Benchmark orchestrator - runs adapters across samples and scores results."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from farsibench.adapters.base import TranscriptionAdapter, TranslationAdapter
from farsibench.harness.cost_tracker import CostEntry, CostTracker
from farsibench.metrics.combined import score_transcription, score_translation
from farsibench.models import (
    AdapterSummary,
    BenchmarkResults,
    Sample,
    SampleScore,
    Track,
)

log = logging.getLogger(__name__)


def run_transcription(
    samples: list[Sample],
    adapters: list[TranscriptionAdapter],
    cost_tracker: CostTracker | None = None,
) -> list[SampleScore]:
    """Run Track A: Transcription benchmark.

    Outer loop: samples (load audio once), inner loop: adapters.
    """
    if cost_tracker is None:
        cost_tracker = CostTracker()

    scores: list[SampleScore] = []

    for i, sample in enumerate(samples):
        log.info("Sample %d/%d: %s", i + 1, len(samples), sample.id)

        for adapter in adapters:
            log.info("  Adapter: %s", adapter.name)
            try:
                result = adapter.transcribe(sample.audio_path)
            except Exception as exc:
                log.error("  FAILED: %s", exc)
                continue

            cost_tracker.record(
                adapter.name,
                CostEntry(
                    cost_usd=result.cost_usd,
                    latency_ms=result.latency_ms,
                    audio_duration_seconds=sample.duration_seconds,
                ),
            )

            t_score = score_transcription(sample.farsi_text, result.text)

            scores.append(
                SampleScore(
                    sample_id=sample.id,
                    adapter_name=adapter.name,
                    track=Track.TRANSCRIPTION,
                    transcription=result,
                    transcription_score=t_score,
                    total_latency_ms=result.latency_ms,
                    total_cost_usd=result.cost_usd,
                )
            )

            log.info("  WER=%.3f CER=%.3f", t_score.wer, t_score.cer)

    return scores


def run_translation(
    samples: list[Sample],
    adapters: list[TranslationAdapter],
    cost_tracker: CostTracker | None = None,
) -> list[SampleScore]:
    """Run Track B: Translation benchmark.

    Uses ground-truth Farsi text (bypasses ASR) to isolate translation quality.
    Requires samples with english_text (Tier 0 / FLEURS only).
    """
    if cost_tracker is None:
        cost_tracker = CostTracker()

    scores: list[SampleScore] = []

    for i, sample in enumerate(samples):
        if not sample.english_text:
            log.warning("Sample %s has no English text, skipping translation", sample.id)
            continue

        log.info("Sample %d/%d: %s", i + 1, len(samples), sample.id)

        for adapter in adapters:
            log.info("  Adapter: %s", adapter.name)
            try:
                result = adapter.translate(sample.farsi_text)
            except Exception as exc:
                log.error("  FAILED: %s", exc)
                continue

            cost_tracker.record(
                adapter.name,
                CostEntry(
                    cost_usd=result.cost_usd,
                    latency_ms=result.latency_ms,
                ),
            )

            t_score = score_translation(
                hypothesis=result.text,
                reference=sample.english_text,
                source=sample.farsi_text,
            )

            scores.append(
                SampleScore(
                    sample_id=sample.id,
                    adapter_name=adapter.name,
                    track=Track.TRANSLATION,
                    translation=result,
                    translation_score=t_score,
                    total_latency_ms=result.latency_ms,
                    total_cost_usd=result.cost_usd,
                )
            )

            log.info(
                "  BLEU=%.1f chrF++=%.1f",
                t_score.bleu,
                t_score.chrf,
            )

    return scores


def summarize_scores(scores: list[SampleScore]) -> list[AdapterSummary]:
    """Aggregate sample scores into per-adapter summaries."""
    from collections import defaultdict

    by_adapter: dict[str, list[SampleScore]] = defaultdict(list)
    for score in scores:
        by_adapter[score.adapter_name].append(score)

    summaries: list[AdapterSummary] = []
    for adapter_name, adapter_scores in by_adapter.items():
        track = adapter_scores[0].track
        n = len(adapter_scores)

        # Transcription aggregates
        wers = [s.transcription_score.wer for s in adapter_scores if s.transcription_score]
        cers = [s.transcription_score.cer for s in adapter_scores if s.transcription_score]

        # Translation aggregates
        bleus = [s.translation_score.bleu for s in adapter_scores if s.translation_score]
        chrfs = [s.translation_score.chrf for s in adapter_scores if s.translation_score]
        comets = [
            s.translation_score.comet
            for s in adapter_scores
            if s.translation_score and s.translation_score.comet is not None
        ]

        # Cost/latency
        total_cost = sum(s.total_cost_usd for s in adapter_scores)
        latencies = sorted(s.total_latency_ms for s in adapter_scores)
        p50 = latencies[len(latencies) // 2] if latencies else 0.0
        p95_idx = int(len(latencies) * 0.95) if latencies else 0
        p95 = latencies[min(p95_idx, len(latencies) - 1)] if latencies else 0.0

        summaries.append(
            AdapterSummary(
                adapter_name=adapter_name,
                track=track,
                num_samples=n,
                mean_wer=sum(wers) / len(wers) if wers else 0.0,
                mean_cer=sum(cers) / len(cers) if cers else 0.0,
                mean_bleu=sum(bleus) / len(bleus) if bleus else 0.0,
                mean_chrf=sum(chrfs) / len(chrfs) if chrfs else 0.0,
                mean_comet=sum(comets) / len(comets) if comets else None,
                total_cost_usd=total_cost,
                p50_latency_ms=p50,
                p95_latency_ms=p95,
            )
        )

    return summaries


def run_benchmark(
    samples: list[Sample],
    track: Track,
    transcription_adapters: list[TranscriptionAdapter] | None = None,
    translation_adapters: list[TranslationAdapter] | None = None,
    dataset_name: str = "",
    tier: int = 0,
) -> BenchmarkResults:
    """Run a complete benchmark for the given track.

    Args:
        samples: List of benchmark samples.
        track: Which evaluation track to run.
        transcription_adapters: Adapters for Track A/C.
        translation_adapters: Adapters for Track B/C.
        dataset_name: Name of the dataset being benchmarked.
        tier: Dataset tier number.

    Returns:
        Complete BenchmarkResults with scores and summaries.
    """
    cost_tracker = CostTracker()

    if track == Track.TRANSCRIPTION:
        if not transcription_adapters:
            raise ValueError("No transcription adapters provided")
        scores = run_transcription(samples, transcription_adapters, cost_tracker)
    elif track == Track.TRANSLATION:
        if not translation_adapters:
            raise ValueError("No translation adapters provided")
        scores = run_translation(samples, translation_adapters, cost_tracker)
    else:
        raise ValueError(f"Track {track} not yet implemented")

    summaries = summarize_scores(scores)

    return BenchmarkResults(
        dataset=dataset_name,
        tier=tier,
        track=track.value,
        timestamp=datetime.now(UTC).isoformat(),
        num_samples=len(samples),
        scores=scores,
        summaries=summaries,
    )
