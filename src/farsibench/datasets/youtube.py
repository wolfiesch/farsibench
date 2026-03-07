"""YouTube Farsi lecture dataset loader."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from farsibench.datasets.base import DatasetLoader
from farsibench.models import DatasetTier, Sample

log = logging.getLogger(__name__)


class YouTubeLoader(DatasetLoader):
    """YouTube Farsi lectures (Tier 2).

    Downloads audio via yt-dlp and extracts auto-generated captions.
    Captions serve as approximate ground truth only - results should
    be flagged accordingly in reports.

    Requires: yt-dlp (pip install yt-dlp)
    """

    def __init__(self, video_urls: list[str] | None = None) -> None:
        self._urls = video_urls or []

    @property
    def name(self) -> str:
        return "YouTube Farsi"

    @property
    def tier(self) -> DatasetTier:
        return DatasetTier.TIER_2

    @property
    def has_english(self) -> bool:
        return False

    @property
    def disk_size_gb(self) -> float:
        return 1.0

    def download(self, cache_dir: Path) -> None:
        if not self._urls:
            log.warning("No YouTube URLs configured")
            return

        import subprocess

        out_dir = cache_dir / "youtube"
        out_dir.mkdir(parents=True, exist_ok=True)

        for url in self._urls:
            log.info("Downloading: %s", url)
            subprocess.run(
                [
                    "yt-dlp",
                    "--extract-audio",
                    "--audio-format", "wav",
                    "--write-auto-sub",
                    "--sub-lang", "fa",
                    "--sub-format", "json3",
                    "--output", str(out_dir / "%(id)s.%(ext)s"),
                    url,
                ],
                check=True,
            )

    def load(
        self,
        cache_dir: Path,
        max_samples: int | None = None,
    ) -> list[Sample]:
        yt_dir = cache_dir / "youtube"
        if not yt_dir.exists():
            log.warning("YouTube cache directory not found: %s", yt_dir)
            return []

        samples: list[Sample] = []
        audio_files = sorted(yt_dir.glob("*.wav"))

        for audio_path in audio_files:
            video_id = audio_path.stem
            caption_path = yt_dir / f"{video_id}.fa.json3"

            if not caption_path.exists():
                log.warning(
                    "No captions for %s, skipping", video_id,
                )
                continue

            segments = _parse_json3_captions(caption_path)
            for i, seg in enumerate(segments):
                if max_samples and len(samples) >= max_samples:
                    break

                samples.append(
                    Sample(
                        id=f"yt_{video_id}_{i}",
                        audio_path=audio_path,
                        farsi_text=seg["text"],
                        dataset="youtube",
                        duration_seconds=seg.get("duration", 0.0),
                    )
                )

            if max_samples and len(samples) >= max_samples:
                break

        log.info("Loaded %d YouTube segments", len(samples))
        return samples


def _parse_json3_captions(path: Path) -> list[dict]:
    """Parse YouTube json3 caption format into segments."""
    with open(path) as f:
        data = json.load(f)

    segments: list[dict] = []
    events = data.get("events", [])

    for event in events:
        segs = event.get("segs", [])
        if not segs:
            continue

        text = "".join(s.get("utf8", "") for s in segs).strip()
        text = re.sub(r"\s+", " ", text)

        if not text or len(text) < 5:
            continue

        start_ms = event.get("tStartMs", 0)
        duration_ms = event.get("dDurationMs", 0)

        segments.append({
            "text": text,
            "start_seconds": start_ms / 1000.0,
            "duration": duration_ms / 1000.0,
        })

    return segments
