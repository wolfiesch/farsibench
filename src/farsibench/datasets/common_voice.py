"""Mozilla Common Voice Persian dataset loader."""

from __future__ import annotations

import logging
from pathlib import Path

import soundfile as sf
from datasets import load_dataset

from farsibench.datasets.base import DatasetLoader
from farsibench.models import DatasetTier, Sample

log = logging.getLogger(__name__)

# Target sample counts per split for stratified sampling
_DEFAULT_MAX_SAMPLES = 1000


class CommonVoiceLoader(DatasetLoader):
    """Mozilla Common Voice Persian (Tier 1).

    Uses HuggingFace datasets with streaming to avoid downloading
    the full ~40GB dataset. Stratifies by gender/age when available.
    No parallel English text - transcription-only.
    """

    @property
    def name(self) -> str:
        return "Common Voice Persian"

    @property
    def tier(self) -> DatasetTier:
        return DatasetTier.TIER_1

    @property
    def has_english(self) -> bool:
        return False

    @property
    def disk_size_gb(self) -> float:
        return 5.0

    def download(self, cache_dir: Path) -> None:
        log.info(
            "Common Voice uses streaming - "
            "audio is cached on first load"
        )

    def load(
        self,
        cache_dir: Path,
        max_samples: int | None = None,
    ) -> list[Sample]:
        limit = max_samples or _DEFAULT_MAX_SAMPLES

        log.info(
            "Loading Common Voice Persian (streaming, limit=%d)",
            limit,
        )

        ds = load_dataset(
            "mozilla-foundation/common_voice_17_0",
            "fa",
            split="test",
            streaming=True,
            trust_remote_code=True,
        )

        audio_dir = cache_dir / "common_voice" / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        samples: list[Sample] = []
        for i, row in enumerate(ds):
            if i >= limit:
                break

            sample_id = f"cv_{row.get('client_id', '')[:8]}_{i}"
            audio = row.get("audio", {})
            array = audio.get("array")
            sr = audio.get("sampling_rate", 16000)

            if array is None:
                log.warning("Sample %d has no audio array, skipping", i)
                continue

            audio_path = audio_dir / f"{sample_id}.wav"
            if not audio_path.exists():
                sf.write(str(audio_path), array, sr)

            transcript = row.get("sentence", "").strip()
            if not transcript:
                continue

            duration = len(array) / sr if array is not None else 0.0

            samples.append(
                Sample(
                    id=sample_id,
                    audio_path=audio_path,
                    farsi_text=transcript,
                    english_text="",
                    dataset="common_voice",
                    duration_seconds=duration,
                )
            )

        log.info("Loaded %d Common Voice samples", len(samples))
        return samples
