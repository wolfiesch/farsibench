"""FarsiBench CLI - benchmark suite for Farsi/Persian ASR and translation."""

from __future__ import annotations

import typer
from rich.console import Console

app = typer.Typer(
    name="farsibench",
    help="Benchmark suite for evaluating LLM performance on Farsi/Persian ASR and translation.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def normalize_test(
    text: str = typer.Argument(help="Farsi text to normalize"),
) -> None:
    """Test the normalization pipeline on input text."""
    from farsibench.normalize import default_pipeline

    pipeline = default_pipeline()
    result = pipeline(text)
    console.print(f"[bold]Input:[/bold]  {text}")
    console.print(f"[bold]Output:[/bold] {result}")


@app.command()
def download(
    dataset: str = typer.Option("fleurs", help="Dataset to download: fleurs, common-voice"),
) -> None:
    """Download and cache a benchmark dataset."""
    from farsibench.config import get_settings
    from farsibench.datasets import get_loader

    settings = get_settings()
    loader = get_loader(dataset)

    console.print(f"[bold]Downloading {loader.name}[/bold] (~{loader.disk_size_gb:.1f} GB)...")
    loader.download(settings.cache_path)
    console.print(f"[green]Done.[/green] Cached at {settings.cache_path}")


@app.command()
def list_adapters() -> None:
    """Show available model adapters and their capabilities."""
    from rich.table import Table

    from farsibench.adapters import get_transcription_adapters, get_translation_adapters

    table = Table(title="Available Adapters")
    table.add_column("Name", style="bold")
    table.add_column("Provider")
    table.add_column("Type")
    table.add_column("Local")
    table.add_column("Capabilities")

    for adapter in get_transcription_adapters():
        info = adapter.info
        table.add_row(
            info.name,
            info.provider,
            "Transcription",
            "Yes" if info.is_local else "No",
            ", ".join(sorted(info.capabilities)),
        )

    for adapter in get_translation_adapters():
        info = adapter.info
        table.add_row(
            info.name,
            info.provider,
            "Translation",
            "Yes" if info.is_local else "No",
            ", ".join(sorted(info.capabilities)),
        )

    console.print(table)


@app.command()
def benchmark(
    tier: int = typer.Option(0, help="Dataset tier (0=FLEURS, 1=Common Voice, 2=YouTube)"),
    track: str = typer.Option(
        "transcription", help="Evaluation track: transcription, translation, end-to-end"
    ),
    adapter: str | None = typer.Option(None, help="Run only this adapter"),
    max_samples: int | None = typer.Option(None, help="Limit number of samples"),
    all_tracks: bool = typer.Option(False, "--all-tracks", help="Run all tracks"),
    output: str = typer.Option("results/", help="Output directory"),
) -> None:
    """Run the benchmark evaluation."""
    import json
    from pathlib import Path

    from farsibench.adapters import get_transcription_adapters, get_translation_adapters
    from farsibench.config import get_settings
    from farsibench.datasets import get_loader
    from farsibench.harness.runner import run_benchmark
    from farsibench.models import Track

    settings = get_settings()

    # Resolve track
    track_map = {
        "transcription": Track.TRANSCRIPTION,
        "translation": Track.TRANSLATION,
        "end-to-end": Track.END_TO_END,
        "end_to_end": Track.END_TO_END,
    }
    resolved_track = track_map.get(track.lower())
    if resolved_track is None:
        console.print(f"[red]Unknown track: {track}[/red]")
        raise typer.Exit(1)

    # Load dataset
    dataset_names = {0: "fleurs", 1: "common-voice", 2: "youtube"}
    dataset_name = dataset_names.get(tier, "fleurs")
    loader = get_loader(dataset_name)

    console.print(f"[bold]Loading {loader.name}...[/bold]")
    samples = loader.load(settings.cache_path, max_samples=max_samples)
    console.print(f"Loaded {len(samples)} samples")

    # Get adapters
    t_adapters = get_transcription_adapters() if resolved_track != Track.TRANSLATION else None
    l_adapters = get_translation_adapters() if resolved_track != Track.TRANSCRIPTION else None

    # Filter to specific adapter if requested
    if adapter:
        if t_adapters:
            t_adapters = [a for a in t_adapters if a.name == adapter]
        if l_adapters:
            l_adapters = [a for a in l_adapters if a.name == adapter]

    console.print(f"[bold]Running {resolved_track.value} benchmark...[/bold]")
    results = run_benchmark(
        samples,
        track=resolved_track,
        transcription_adapters=t_adapters,
        translation_adapters=l_adapters,
        dataset_name=loader.name,
        tier=tier,
    )

    # Save results
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"

    # Serialize dataclasses to JSON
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

    with open(results_path, "w") as f:
        json.dump(_to_dict(results), f, indent=2, default=str)

    console.print(f"[green]Results saved to {results_path}[/green]")

    # Print summary table
    from rich.table import Table

    table = Table(title="Benchmark Summary")
    table.add_column("Adapter", style="bold")
    table.add_column("Samples")

    table.add_column("Cost")

    if resolved_track == Track.TRANSCRIPTION:
        table.add_column("Mean WER")
        table.add_column("Mean CER")
        for s in results.summaries:
            table.add_row(
                s.adapter_name, str(s.num_samples),
                f"${s.total_cost_usd:.4f}",
                f"{s.mean_wer:.3f}", f"{s.mean_cer:.3f}",
            )
    else:
        table.add_column("Mean BLEU")
        table.add_column("Mean chrF++")
        for s in results.summaries:
            table.add_row(
                s.adapter_name, str(s.num_samples),
                f"${s.total_cost_usd:.4f}",
                f"{s.mean_bleu:.1f}", f"{s.mean_chrf:.1f}",
            )

    console.print(table)


@app.command()
def report(
    input: str = typer.Option(..., help="Path to results.json"),
    output: str = typer.Option("results/", help="Output directory for reports"),
) -> None:
    """Generate reports from benchmark results."""
    import json
    from pathlib import Path

    from farsibench.results.renderer import render_csv, render_markdown

    with open(input) as f:
        data = json.load(f)

    # Reconstruct BenchmarkResults for rendering
    from farsibench.models import AdapterSummary, BenchmarkResults, Track

    def _parse_track(val: str) -> Track:
        """Parse track from JSON - handles both 'transcription' and 'Track.TRANSCRIPTION'."""
        try:
            return Track(val)
        except ValueError:
            # Legacy format: "Track.TRANSCRIPTION" -> extract the value
            for t in Track:
                if t.name in val.upper():
                    return t
            return Track.TRANSCRIPTION

    summaries = [
        AdapterSummary(
            adapter_name=s["adapter_name"],
            track=_parse_track(s["track"]),
            num_samples=s["num_samples"],
            mean_wer=s.get("mean_wer", 0),
            mean_cer=s.get("mean_cer", 0),
            mean_bleu=s.get("mean_bleu", 0),
            mean_chrf=s.get("mean_chrf", 0),
            mean_comet=s.get("mean_comet"),
            total_cost_usd=s.get("total_cost_usd", 0),
            p50_latency_ms=s.get("p50_latency_ms", 0),
            p95_latency_ms=s.get("p95_latency_ms", 0),
        )
        for s in data.get("summaries", [])
    ]

    results = BenchmarkResults(
        dataset=data.get("dataset", ""),
        tier=data.get("tier", 0),
        track=data.get("track", ""),
        timestamp=data.get("timestamp", ""),
        num_samples=data.get("num_samples", 0),
        summaries=summaries,
    )

    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write Markdown summary
    md = render_markdown(results)
    md_path = output_dir / "summary.md"
    md_path.write_text(md)
    console.print(f"[green]Markdown summary: {md_path}[/green]")

    # Write CSV
    csv_text = render_csv(results)
    csv_path = output_dir / "summary.csv"
    csv_path.write_text(csv_text)
    console.print(f"[green]CSV summary: {csv_path}[/green]")

    # Print to console
    console.print(md)


@app.command()
def dashboard(
    input: str = typer.Option(..., help="Path to results.json"),
    output: str = typer.Option("results/dashboard.html", help="Output HTML file"),
) -> None:
    """Generate interactive HTML dashboard."""
    import json
    from pathlib import Path

    from farsibench.results.html_dashboard import generate_dashboard

    with open(input) as f:
        data = json.load(f)

    output_path = Path(output)
    generate_dashboard(data, output_path)
    console.print(f"[green]Dashboard generated: {output_path}[/green]")
