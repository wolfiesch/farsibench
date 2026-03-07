# CLAUDE.md - FarsiBench

## What This Project Is

FarsiBench is a benchmark suite evaluating LLM performance across the full Farsi audio pipeline:
- **Track A**: Transcription (Audio -> Farsi text) - WER/CER metrics
- **Track B**: Translation (Farsi text -> English) - BLEU/chrF++/COMET metrics
- **Track C**: End-to-End (Audio -> English) - Combined metrics + cost/latency

## Quick Reference

```bash
uv sync
uv run pytest
uv run farsibench download --dataset fleurs
uv run farsibench benchmark --tier 0 --track transcription --output results/
uv run farsibench report --input results/results.json --output results/
uv run farsibench dashboard --input results/results.json --output results/dashboard.html
```

## Architecture

```
src/farsibench/
  cli.py              # Typer CLI
  config.py           # Pydantic Settings
  models.py           # Core dataclasses
  normalize/          # Persian text normalization pipeline
  metrics/            # WER, CER, BLEU, chrF++, COMET
  datasets/           # FLEURS, Common Voice, YouTube loaders
  adapters/           # Transcription + translation model adapters
  harness/            # Benchmark runner + cost tracking
  results/            # JSON/Markdown/HTML output
```

## Key Patterns

- **Adapters**: ABC-based with `info` property, try/except import guards in registry
- **Normalization**: Applied to BOTH reference and hypothesis before scoring
- **Datasets**: Tiered (0=FLEURS parallel, 1=Common Voice, 2=YouTube)
- **Runner**: Outer loop samples, inner loop adapters (load audio once, run all models)

## Conventions

- Python 3.11+, type hints required
- Package manager: `uv`
- Linter: `ruff` (line-length 100)
- Test runner: `pytest`
- Build backend: hatchling
- Commit style: conventional commits
