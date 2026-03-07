"""Per-sample cost and latency accumulation."""

from __future__ import annotations

import statistics
from dataclasses import dataclass


@dataclass
class CostEntry:
    """Single cost/latency entry for one sample."""

    cost_usd: float = 0.0
    latency_ms: float = 0.0
    audio_duration_seconds: float = 0.0


class CostTracker:
    """Accumulates cost and latency per adapter across samples.

    In-memory tracking - no database needed since benchmark runs are finite.
    """

    def __init__(self) -> None:
        self._entries: dict[str, list[CostEntry]] = {}

    def record(self, adapter_name: str, entry: CostEntry) -> None:
        """Record a cost/latency entry for an adapter."""
        if adapter_name not in self._entries:
            self._entries[adapter_name] = []
        self._entries[adapter_name].append(entry)

    def total_cost(self, adapter_name: str) -> float:
        """Total cost in USD for an adapter."""
        return sum(e.cost_usd for e in self._entries.get(adapter_name, []))

    def total_audio_minutes(self, adapter_name: str) -> float:
        """Total audio minutes processed by an adapter."""
        return sum(e.audio_duration_seconds for e in self._entries.get(adapter_name, [])) / 60.0

    def cost_per_audio_minute(self, adapter_name: str) -> float:
        """Cost per audio minute for an adapter."""
        minutes = self.total_audio_minutes(adapter_name)
        if minutes == 0:
            return 0.0
        return self.total_cost(adapter_name) / minutes

    def p50_latency(self, adapter_name: str) -> float:
        """Median latency in ms for an adapter."""
        latencies = [e.latency_ms for e in self._entries.get(adapter_name, [])]
        if not latencies:
            return 0.0
        return statistics.median(latencies)

    def p95_latency(self, adapter_name: str) -> float:
        """95th percentile latency in ms for an adapter."""
        latencies = sorted(e.latency_ms for e in self._entries.get(adapter_name, []))
        if not latencies:
            return 0.0
        idx = int(len(latencies) * 0.95)
        return latencies[min(idx, len(latencies) - 1)]

    def adapter_names(self) -> list[str]:
        """Get all adapter names that have entries."""
        return list(self._entries.keys())
