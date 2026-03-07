# FarsiBench Scoring Methodology

## Overview

FarsiBench evaluates model performance across three dimensions:
1. **Quality** - How accurate are the outputs?
2. **Cost** - How much does each model cost per sample?
3. **Latency** - How fast is each model?

## Text Normalization

All scoring uses normalized text for both references and hypotheses. This is critical for Farsi because:

- **Unicode ambiguity**: Arabic and Persian share characters with different codepoints (ي vs ی, ك vs ک). Models may output either variant.
- **ZWNJ inconsistency**: The zero-width non-joiner (half-space) is used inconsistently across models and reference texts.
- **Diacritics**: Vowel marks (Fathah, Kasrah, Dammah) are rarely written in modern Farsi but some ASR systems include them.

### Pipeline Steps

| Step | Purpose | Example |
|------|---------|---------|
| Arabic->Persian chars | Unify codepoints | كتاب -> کتاب |
| ZWNJ normalization | Standardize half-spaces | می‌روم / می روم -> canonical |
| Remove diacritics | Strip vowel marks | کِتابْ -> کتاب |
| Digit normalization | Unify number systems | ۱۲۳ / ١٢٣ -> canonical |
| Punctuation normalization | Standardize quotes/marks | «» -> "" |
| Whitespace collapse | Remove extra spaces | |

The same pipeline is applied to both reference and hypothesis text before any metric computation. This ensures differences in Unicode normalization don't penalize models unfairly.

**ParsiNorm integration**: The `parsinorm` package can be optionally enabled via `use_parsinorm=True` for speech-specific normalization (URL expansion, number-to-word conversion). This is disabled by default for reproducibility.

## Transcription Metrics (Track A)

### Word Error Rate (WER)

WER measures the edit distance between reference and hypothesis at the word level:

```
WER = (Substitutions + Deletions + Insertions) / Reference Words
```

Computed via the `jiwer` library after normalization. Lower is better. A WER of 0.05 means 5% of words were incorrect.

### Character Error Rate (CER)

CER operates at the character level, which is more forgiving for agglutinative languages like Farsi where word boundaries are ambiguous:

```
CER = (Char Substitutions + Char Deletions + Char Insertions) / Reference Characters
```

CER is generally lower than WER for Farsi and better captures partial word matches.

## Translation Metrics (Track B)

### BLEU

BiLingual Evaluation Understudy measures n-gram overlap between hypothesis and reference translations. Uses `sacrebleu` for reproducible, tokenization-independent scoring.

- Range: 0-100 (higher is better)
- Computed at the sentence level via `sacrebleu.sentence_bleu()`
- BLEU is the most widely reported MT metric but has known limitations with morphologically rich source languages

### chrF++

Character-level F-score with word n-grams. More robust than BLEU for:
- Farsi transliterations (character-level matching catches partial overlap)
- Short sentences where BLEU's brevity penalty dominates

Computed via `sacrebleu.sentence_chrf(word_order=2)` (the ++ variant includes word bigrams).

### COMET (Optional)

Neural quality estimation using Unbabel's COMET model (`wmt22-comet-da`). Takes three inputs:
- Source text (Farsi)
- Machine translation (hypothesis)
- Reference translation (English)

COMET has the highest correlation with human judgment among automated MT metrics. It's optional because the model requires ~2GB disk and GPU benefits.

Install with: `uv sync --extra comet`

## End-to-End Metrics (Track C)

Track C combines Track A and Track B metrics plus:
- **Total latency**: Sum of transcription + translation time
- **Total cost**: Sum of both API calls
- **Cost-efficiency ratio**: Quality metric / total cost (higher = better value)

For true multimodal adapters (like Gemini audio), the "transcription" step produces Farsi text from the same audio, allowing comparison against ground truth.

## Cost Tracking

Per-sample costs are computed from:
- **Audio-based APIs** (Whisper, Scribe): `audio_duration_minutes * cost_per_minute`
- **Token-based APIs** (Claude, GPT, Gemini): `input_tokens/1000 * input_rate + output_tokens/1000 * output_rate`

Aggregate metrics:
- **Total cost**: Sum across all samples
- **Cost per audio minute**: Total cost / total audio duration
- **P50/P95 latency**: Median and 95th percentile response times

## Baselines

Expected approximate performance on FLEURS Persian:

| Model | WER (approx) | Source |
|-------|:---:|--------|
| ElevenLabs Scribe | ~3% | Published benchmarks |
| Whisper large-v3 | ~5-8% | Community reports |
| Whisper base | ~15-25% | Community reports |

If benchmark results deviate significantly from these baselines, the normalization pipeline should be investigated first.

## Reproducibility

To reproduce results:
1. Use the same FLEURS test split (loaded via `datasets` library)
2. Use the same normalization pipeline (default settings, `use_parsinorm=False`)
3. Pin model versions in `.env` (e.g., `OPENAI_MODEL=gpt-4o`)
4. Report the exact commit hash of FarsiBench used
