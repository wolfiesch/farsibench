"""Combined scoring for end-to-end evaluation."""

from __future__ import annotations

from farsibench.metrics.transcription import compute_cer, compute_wer
from farsibench.metrics.translation import compute_bleu, compute_chrf, compute_comet
from farsibench.models import TranscriptionScore, TranslationScore


def score_transcription(reference: str, hypothesis: str) -> TranscriptionScore:
    """Score a transcription result against reference."""
    return TranscriptionScore(
        wer=compute_wer(reference, hypothesis),
        cer=compute_cer(reference, hypothesis),
    )


def score_translation(
    hypothesis: str,
    reference: str,
    source: str = "",
) -> TranslationScore:
    """Score a translation result against reference.

    Args:
        hypothesis: Model-generated English translation.
        reference: Ground-truth English translation.
        source: Original Farsi text (needed for COMET).
    """
    comet = None
    if source:
        comet = compute_comet(source, hypothesis, reference)

    return TranslationScore(
        bleu=compute_bleu(hypothesis, reference),
        chrf=compute_chrf(hypothesis, reference),
        comet=comet,
    )
