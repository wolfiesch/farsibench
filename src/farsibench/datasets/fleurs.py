"""FLEURS Persian dataset loader with English cross-reference."""

from __future__ import annotations

import logging
from pathlib import Path

import soundfile as sf
from datasets import load_dataset  # type: ignore[import-untyped]

from farsibench.datasets.base import DatasetLoader
from farsibench.models import DatasetTier, Sample

log = logging.getLogger(__name__)


class FleursLoader(DatasetLoader):
    """Load Google FLEURS Persian test split with English parallel text.

    FLEURS is a parallel corpus where the same sentences exist across 102
    languages. We load both fa_ir (Persian) and en_us (English) test splits
    and join them on the `id` field to get ground-truth for both transcription
    and translation evaluation.
    """

    @property
    def name(self) -> str:
        return "FLEURS Persian"

    @property
    def tier(self) -> DatasetTier:
        return DatasetTier.TIER_0

    @property
    def disk_size_gb(self) -> float:
        return 2.0

    def download(self, cache_dir: Path) -> None:
        """Download FLEURS Persian and English test splits via HuggingFace."""
        log.info("Downloading FLEURS fa_ir test split...")
        load_dataset(
            "google/fleurs",
            "fa_ir",
            split="test",
            cache_dir=str(cache_dir / "fleurs"),
            trust_remote_code=True,
        )

        log.info("Downloading FLEURS en_us test split...")
        load_dataset(
            "google/fleurs",
            "en_us",
            split="test",
            cache_dir=str(cache_dir / "fleurs"),
            trust_remote_code=True,
        )
        log.info("FLEURS download complete.")

    def load(
        self,
        cache_dir: Path,
        max_samples: int | None = None,
    ) -> list[Sample]:
        """Load FLEURS Persian samples with English cross-references.

        Joins Persian and English test splits on the `id` field.
        Each sample includes audio path, Farsi transcription, and
        the parallel English translation.
        """
        log.info("Loading FLEURS fa_ir test split...")
        fa_dataset = load_dataset(
            "google/fleurs",
            "fa_ir",
            split="test",
            cache_dir=str(cache_dir / "fleurs"),
            trust_remote_code=True,
        )

        log.info("Loading FLEURS en_us test split...")
        en_dataset = load_dataset(
            "google/fleurs",
            "en_us",
            split="test",
            cache_dir=str(cache_dir / "fleurs"),
            trust_remote_code=True,
        )

        # Build English lookup by id
        en_by_id: dict[int, str] = {}
        for row in en_dataset:
            en_by_id[row["id"]] = row["transcription"]

        # Build samples with cross-reference
        audio_dir = cache_dir / "fleurs" / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        samples: list[Sample] = []
        for i, row in enumerate(fa_dataset):
            if max_samples is not None and i >= max_samples:
                break

            sample_id = row["id"]
            farsi_text = row["transcription"]
            english_text = en_by_id.get(sample_id, "")

            if not english_text:
                log.warning("No English match for FLEURS id=%d, skipping", sample_id)
                continue

            # Extract audio to wav file
            audio_data = row["audio"]
            audio_path = audio_dir / f"fleurs_{sample_id}.wav"
            if not audio_path.exists():
                sf.write(str(audio_path), audio_data["array"], audio_data["sampling_rate"])

            duration = len(audio_data["array"]) / audio_data["sampling_rate"]

            samples.append(
                Sample(
                    id=f"fleurs_{sample_id}",
                    audio_path=audio_path,
                    farsi_text=farsi_text,
                    english_text=english_text,
                    dataset="fleurs",
                    duration_seconds=duration,
                )
            )

        matched = len(samples)
        total = len(fa_dataset) if max_samples is None else min(max_samples, len(fa_dataset))
        log.info("Loaded %d/%d FLEURS samples with English cross-references", matched, total)

        return samples
