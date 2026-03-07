"""Render benchmark results to JSON, Markdown tables, and CSV."""

from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path

from farsibench.models import BenchmarkResults


def render_json(results: BenchmarkResults, output_path: Path) -> None:
    """Save results to JSON."""
    import dataclasses
    from enum import Enum

    def _to_dict(obj: object) -> object:
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {k: _to_dict(v) for k, v in dataclasses.asdict(obj).items()}
        if isinstance(obj, list):
            return [_to_dict(item) for item in obj]
        if isinstance(obj, dict):
            return {k: _to_dict(v) for k, v in obj.items()}
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, Path):
            return str(obj)
        return obj

    with open(output_path, "w") as f:
        json.dump(_to_dict(results), f, indent=2, default=str)


def render_markdown(results: BenchmarkResults) -> str:
    """Render results as a Markdown summary table."""
    lines: list[str] = []
    lines.append(f"# FarsiBench Results - {results.track.title()}")
    lines.append(
        f"\nDataset: {results.dataset} | Tier: {results.tier}"
        f" | Samples: {results.num_samples}"
    )
    lines.append(f"Timestamp: {results.timestamp}\n")

    if results.track == "transcription":
        lines.append("| Adapter | Samples | Mean WER | Mean CER | Cost (USD) | P50 Latency |")
        lines.append("|---------|---------|----------|----------|------------|-------------|")
        for s in sorted(results.summaries, key=lambda x: x.mean_wer):
            lines.append(
                f"| {s.adapter_name} | {s.num_samples} | {s.mean_wer:.3f} | "
                f"{s.mean_cer:.3f} | ${s.total_cost_usd:.4f} | {s.p50_latency_ms:.0f}ms |"
            )
    elif results.track == "translation":
        lines.append(
            "| Adapter | Samples | Mean BLEU | Mean chrF++ "
            "| COMET | Cost (USD) | P50 Latency |"
        )
        lines.append(
            "|---------|---------|-----------|------------- "
            "|-------|------------|-------------|"
        )
        for s in sorted(results.summaries, key=lambda x: -x.mean_bleu):
            comet_str = f"{s.mean_comet:.3f}" if s.mean_comet is not None else "N/A"
            lines.append(
                f"| {s.adapter_name} | {s.num_samples} | {s.mean_bleu:.1f} | "
                f"{s.mean_chrf:.1f} | {comet_str} | "
                f"${s.total_cost_usd:.4f} | {s.p50_latency_ms:.0f}ms |"
            )

    return "\n".join(lines)


def render_csv(results: BenchmarkResults) -> str:
    """Render results as CSV."""
    output = StringIO()
    writer = csv.writer(output)

    if results.track == "transcription":
        writer.writerow([
            "adapter", "samples", "mean_wer", "mean_cer",
            "cost_usd", "p50_latency_ms",
        ])
        for s in results.summaries:
            writer.writerow([
                s.adapter_name, s.num_samples,
                f"{s.mean_wer:.4f}", f"{s.mean_cer:.4f}",
                f"{s.total_cost_usd:.6f}", f"{s.p50_latency_ms:.1f}",
            ])
    elif results.track == "translation":
        writer.writerow([
            "adapter", "samples", "mean_bleu", "mean_chrf",
            "mean_comet", "cost_usd", "p50_latency_ms",
        ])
        for s in results.summaries:
            comet = f"{s.mean_comet:.4f}" if s.mean_comet is not None else ""
            writer.writerow([
                s.adapter_name, s.num_samples,
                f"{s.mean_bleu:.2f}", f"{s.mean_chrf:.2f}", comet,
                f"{s.total_cost_usd:.6f}", f"{s.p50_latency_ms:.1f}",
            ])

    return output.getvalue()
