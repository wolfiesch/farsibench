"""Benchmark dataset loaders."""

from farsibench.datasets.base import DatasetLoader
from farsibench.datasets.fleurs import FleursLoader

__all__ = ["DatasetLoader", "FleursLoader", "get_loader"]

LOADERS: dict[str, type[DatasetLoader]] = {
    "fleurs": FleursLoader,
}

# Common Voice (optional - requires mozilla-foundation access)
try:
    from farsibench.datasets.common_voice import CommonVoiceLoader

    LOADERS["common-voice"] = CommonVoiceLoader
    LOADERS["common_voice"] = CommonVoiceLoader
except ImportError:
    pass

# YouTube (optional - requires yt-dlp)
try:
    from farsibench.datasets.youtube import YouTubeLoader

    LOADERS["youtube"] = YouTubeLoader
except ImportError:
    pass


def get_loader(name: str) -> DatasetLoader:
    """Get a dataset loader by name."""
    cls = LOADERS.get(name.lower())
    if cls is None:
        available = ", ".join(LOADERS.keys())
        raise ValueError(f"Unknown dataset '{name}'. Available: {available}")
    return cls()
