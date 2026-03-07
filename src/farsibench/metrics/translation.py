"""Translation quality metrics: BLEU, chrF++, and optional COMET."""

from __future__ import annotations

import sacrebleu


def compute_bleu(hypothesis: str, reference: str) -> float:
    """Compute sentence-level BLEU score.

    Args:
        hypothesis: Model-generated translation.
        reference: Ground-truth English translation.

    Returns:
        BLEU score (0-100 scale, as is standard for sacrebleu).
    """
    result = sacrebleu.sentence_bleu(hypothesis, [reference])
    return result.score


def compute_chrf(hypothesis: str, reference: str) -> float:
    """Compute chrF++ score (character-level F-score with word bigrams).

    chrF++ is more robust than BLEU for morphologically rich languages
    and handles transliteration artifacts better.

    Args:
        hypothesis: Model-generated translation.
        reference: Ground-truth English translation.

    Returns:
        chrF++ score (0-100 scale).
    """
    result = sacrebleu.sentence_chrf(hypothesis, [reference], word_order=2)
    return result.score


_comet_model: object | None = None
_comet_available: bool | None = None


def _get_comet_model() -> object | None:
    """Load COMET model once, cache for all subsequent calls.

    Returns the model object, or None if the comet package is not installed.
    """
    global _comet_model, _comet_available  # noqa: PLW0603

    if _comet_available is False:
        return None
    if _comet_model is not None:
        return _comet_model

    try:
        from comet import download_model, load_from_checkpoint  # type: ignore[import-untyped]
    except ImportError:
        _comet_available = False
        return None

    model_path = download_model("Unbabel/wmt22-comet-da")
    _comet_model = load_from_checkpoint(model_path)
    _comet_available = True
    return _comet_model


def compute_comet(
    source: str,
    hypothesis: str,
    reference: str,
) -> float | None:
    """Compute COMET score using the unbabel-comet model.

    COMET is a neural metric that correlates best with human judgment
    for translation quality. Requires the optional [comet] dependency
    and downloads a ~2GB model on first use. The model is loaded once
    and cached for all subsequent calls.

    Args:
        source: Original Farsi text.
        hypothesis: Model-generated English translation.
        reference: Ground-truth English translation.

    Returns:
        COMET score (typically 0.0-1.0), or None if COMET is not available.
    """
    model = _get_comet_model()
    if model is None:
        return None

    data = [{"src": source, "mt": hypothesis, "ref": reference}]
    output = model.predict(data, batch_size=1)  # type: ignore[union-attr]

    scores = output.scores
    if scores:
        return scores[0]
    return None
