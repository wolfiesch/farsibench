"""Core data models for the FarsiBench pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Track(Enum):
    TRANSCRIPTION = "transcription"
    TRANSLATION = "translation"
    END_TO_END = "end_to_end"


class DatasetTier(Enum):
    TIER_0 = 0  # FLEURS (parallel English)
    TIER_1 = 1  # Common Voice
    TIER_2 = 2  # YouTube


@dataclass
class Sample:
    """A single benchmark sample with audio and reference texts."""

    id: str
    audio_path: Path
    farsi_text: str
    english_text: str = ""  # Only available for Tier 0 (FLEURS)
    dataset: str = ""
    duration_seconds: float = 0.0


@dataclass
class ModelInfo:
    """Metadata about a model adapter."""

    name: str
    provider: str
    capabilities: set[str] = field(default_factory=lambda: set())
    is_local: bool = False
    cost_per_audio_minute: float = 0.0
    cost_per_1k_input_tokens: float = 0.0
    cost_per_1k_output_tokens: float = 0.0


@dataclass
class TranscriptionResult:
    """Result from a transcription adapter."""

    text: str
    model: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    audio_duration_seconds: float = 0.0


@dataclass
class TranslationResult:
    """Result from a translation adapter."""

    text: str
    model: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class TranscriptionScore:
    """Scoring for a single transcription result."""

    wer: float = 0.0
    cer: float = 0.0


@dataclass
class TranslationScore:
    """Scoring for a single translation result."""

    bleu: float = 0.0
    chrf: float = 0.0
    comet: float | None = None


@dataclass
class SampleScore:
    """Complete score for one sample evaluated by one adapter."""

    sample_id: str
    adapter_name: str
    track: Track

    transcription: TranscriptionResult | None = None
    translation: TranslationResult | None = None

    transcription_score: TranscriptionScore | None = None
    translation_score: TranslationScore | None = None

    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0


@dataclass
class AdapterSummary:
    """Aggregate results for one adapter across all samples."""

    adapter_name: str
    track: Track
    num_samples: int = 0

    # Transcription aggregates
    mean_wer: float = 0.0
    mean_cer: float = 0.0

    # Translation aggregates
    mean_bleu: float = 0.0
    mean_chrf: float = 0.0
    mean_comet: float | None = None

    # Cost/latency aggregates
    total_cost_usd: float = 0.0
    cost_per_audio_minute: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0


@dataclass
class BenchmarkResults:
    """Complete benchmark run results."""

    dataset: str
    tier: int
    track: str
    timestamp: str = ""
    num_samples: int = 0
    scores: list[SampleScore] = field(default_factory=list)
    summaries: list[AdapterSummary] = field(default_factory=list)
