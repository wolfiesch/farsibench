"""Abstract base for dataset loaders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from farsibench.models import DatasetTier, Sample


class DatasetLoader(ABC):
    """Abstract base class for benchmark dataset loaders."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable dataset name."""
        ...

    @property
    @abstractmethod
    def tier(self) -> DatasetTier:
        """Dataset tier (determines which tracks are available)."""
        ...

    @abstractmethod
    def download(self, cache_dir: Path) -> None:
        """Download/prepare the dataset into cache_dir."""
        ...

    @abstractmethod
    def load(
        self,
        cache_dir: Path,
        max_samples: int | None = None,
    ) -> list[Sample]:
        """Load samples from the cached dataset.

        Args:
            cache_dir: Directory where dataset is cached.
            max_samples: Optional limit on number of samples to load.

        Returns:
            List of Sample objects ready for benchmarking.
        """
        ...

    @property
    def has_english(self) -> bool:
        """Whether this dataset has parallel English translations."""
        return self.tier == DatasetTier.TIER_0

    @property
    def disk_size_gb(self) -> float:
        """Estimated disk usage in GB."""
        return 0.0
