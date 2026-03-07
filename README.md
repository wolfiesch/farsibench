# FarsiBench

A comprehensive benchmark suite for evaluating LLM performance on Farsi/Persian speech recognition and translation.

## What It Does

FarsiBench evaluates models across three tracks:

| Track | Pipeline | Metrics |
|-------|----------|---------|
| **A - Transcription** | Audio -> Farsi text | WER, CER |
| **B - Translation** | Farsi text -> English | BLEU, chrF++, COMET |
| **C - End-to-End** | Audio -> English | All of the above + cost/latency |

Unlike ASR-only benchmarks (e.g., PSRB), FarsiBench evaluates the full pipeline from speech to English translation, with cost-efficiency analysis across commercial and open-source models.

## Quick Start

```bash
# Install
git clone https://github.com/your-org/farsibench.git
cd farsibench
uv sync

# Download FLEURS dataset (~2 GB)
uv run farsibench download --dataset fleurs

# Run transcription benchmark with local Whisper
uv run farsibench benchmark --tier 0 --track transcription --max-samples 50

# Generate reports
uv run farsibench report --input results/results.json --output results/
uv run farsibench dashboard --input results/results.json --output results/dashboard.html
```

## Configuration

Copy `.env.example` to `.env` and add your API keys:

```env
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=AI...
ELEVENLABS_API_KEY=...
```

Models without API keys are automatically skipped. Local Whisper runs without any key.

## Supported Models

### Transcription (Track A)
| Model | Type | Key Required |
|-------|------|:---:|
| Whisper (base/small/medium/large-v3) | Local | No |
| OpenAI Whisper API | Cloud | Yes |
| ElevenLabs Scribe v2 | Cloud | Yes |
| Gemini 2.5 Pro (audio) | Cloud | Yes |

### Translation (Track B)
| Model | Type | Key Required |
|-------|------|:---:|
| Claude Sonnet 4.6 | Cloud | Yes |
| GPT-4o | Cloud | Yes |
| Gemini 2.5 Pro | Cloud | Yes |

### End-to-End (Track C)
| Model | Method |
|-------|--------|
| Gemini 2.5 Pro | True multimodal (audio -> English) |
| Whisper + Claude | Pipeline composite |
| Whisper + GPT-4o | Pipeline composite |

## Dataset Tiers

| Tier | Dataset | Samples | English? | Use Case |
|------|---------|---------|:---:|----------|
| 0 | FLEURS Persian | ~3K | Yes | All three tracks |
| 1 | Common Voice | ~300h (sampled) | No | Transcription only |
| 2 | YouTube lectures | Variable | No | Transcription only |

FLEURS is the primary benchmark dataset - it's the only tier with parallel English text, enabling all three evaluation tracks.

## CLI Commands

```bash
uv run farsibench download --dataset fleurs       # Download dataset
uv run farsibench list-adapters                    # Show available models
uv run farsibench benchmark --help                 # Run benchmark
uv run farsibench report --input results.json      # Generate Markdown/CSV
uv run farsibench dashboard --input results.json   # Generate HTML dashboard
uv run farsibench normalize-test "متن فارسی"       # Test normalization
```

### Benchmark Options

```bash
--tier 0|1|2          # Dataset tier (default: 0)
--track transcription|translation|end-to-end
--adapter NAME        # Run specific adapter only
--max-samples N       # Limit sample count
--output DIR          # Output directory (default: results/)
```

## Text Normalization

FarsiBench applies identical normalization to both reference and model output before scoring:

1. Arabic-to-Persian character mapping (ي->ی, ك->ک)
2. ZWNJ (half-space) normalization
3. Diacritics removal (Fathah, Kasrah, etc.)
4. Digit normalization (Persian/Arabic -> canonical)
5. Punctuation normalization
6. Whitespace collapse

This ensures fair comparison across models that may produce different Unicode representations of the same text.

## Architecture

```
src/farsibench/
  cli.py              # Typer CLI entry point
  config.py           # Pydantic Settings (env vars)
  models.py           # Core dataclasses
  normalize/          # Persian text normalization
  metrics/            # WER, CER, BLEU, chrF++, COMET
  datasets/           # FLEURS, Common Voice, YouTube loaders
  adapters/           # Model adapter ABC + implementations
  harness/            # Benchmark runner + cost tracking
  results/            # JSON, Markdown, CSV, HTML renderers
```

## Development

```bash
uv sync
uv run pytest                    # Run tests (82 tests)
uv run ruff check .              # Lint
uv run farsibench normalize-test "تست"  # Smoke test
```

## Scoring Methodology

See [docs/methodology.md](docs/methodology.md) for details on:
- Normalization pipeline rationale
- WER/CER computation with jiwer
- BLEU/chrF++ via sacrebleu
- Optional COMET neural quality estimation
- Cost-efficiency analysis

## License

MIT
