"""Transcription quality metrics: WER and CER via jiwer."""

from __future__ import annotations

import jiwer

from farsibench.normalize import default_pipeline


def compute_wer(
    reference: str,
    hypothesis: str,
    normalize: bool = True,
) -> float:
    """Compute Word Error Rate between reference and hypothesis.

    Args:
        reference: Ground-truth transcription.
        hypothesis: Model-generated transcription.
        normalize: Whether to apply Persian normalization before scoring.

    Returns:
        WER as a float between 0.0 and 1.0+ (can exceed 1.0 for very poor output).
    """
    if normalize:
        pipeline = default_pipeline()
        reference = pipeline(reference)
        hypothesis = pipeline(hypothesis)

    if not reference.strip():
        return 0.0 if not hypothesis.strip() else 1.0

    return jiwer.wer(reference, hypothesis)


def compute_cer(
    reference: str,
    hypothesis: str,
    normalize: bool = True,
) -> float:
    """Compute Character Error Rate between reference and hypothesis.

    CER is more forgiving than WER for agglutinative languages like Farsi,
    where word boundary errors inflate WER disproportionately.

    Args:
        reference: Ground-truth transcription.
        hypothesis: Model-generated transcription.
        normalize: Whether to apply Persian normalization before scoring.

    Returns:
        CER as a float between 0.0 and 1.0+.
    """
    if normalize:
        pipeline = default_pipeline()
        reference = pipeline(reference)
        hypothesis = pipeline(hypothesis)

    if not reference.strip():
        return 0.0 if not hypothesis.strip() else 1.0

    return jiwer.cer(reference, hypothesis)
