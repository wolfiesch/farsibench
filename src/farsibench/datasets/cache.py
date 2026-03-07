"""Disk cache management for downloaded datasets."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)


def get_cache_size_gb(cache_dir: Path) -> float:
    """Get total size of cache directory in GB."""
    if not cache_dir.exists():
        return 0.0
    total = sum(f.stat().st_size for f in cache_dir.rglob("*") if f.is_file())
    return total / (1024**3)


def cleanup_cache(cache_dir: Path, max_gb: float = 60.0) -> None:
    """Remove oldest cached datasets if total exceeds max_gb.

    Uses directory modification time to determine age.
    """
    current = get_cache_size_gb(cache_dir)
    if current <= max_gb:
        return

    log.warning("Cache %.1f GB exceeds limit %.1f GB, cleaning up...", current, max_gb)

    # Sort subdirectories by modification time (oldest first)
    subdirs = sorted(
        (d for d in cache_dir.iterdir() if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
    )

    for subdir in subdirs:
        if get_cache_size_gb(cache_dir) <= max_gb:
            break
        size = get_cache_size_gb(subdir)
        log.info("Removing %s (%.1f GB)", subdir.name, size)
        shutil.rmtree(subdir)

    log.info("Cache now %.1f GB", get_cache_size_gb(cache_dir))
