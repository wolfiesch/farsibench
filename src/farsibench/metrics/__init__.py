"""Evaluation metrics for transcription and translation quality."""

from farsibench.metrics.transcription import compute_cer, compute_wer

__all__ = ["compute_wer", "compute_cer"]
