"""Composable text normalization pipeline."""

from __future__ import annotations

from collections.abc import Callable

from farsibench.normalize.common import collapse_whitespace, normalize_punctuation, strip_text
from farsibench.normalize.persian import (
    arabic_to_persian_chars,
    normalize_numbers,
    normalize_zwnj,
    remove_diacritics,
)


class NormalizationPipeline:
    """A composable chain of normalization steps.

    Each step is a callable that takes a string and returns a string.
    Steps are applied in order.
    """

    def __init__(self, steps: list[Callable[[str], str]] | None = None) -> None:
        self.steps = steps or []

    def add(self, step: Callable[[str], str]) -> NormalizationPipeline:
        """Add a step and return self for chaining."""
        self.steps.append(step)
        return self

    def apply(self, text: str) -> str:
        """Apply all normalization steps in sequence."""
        for step in self.steps:
            text = step(text)
        return text

    def __call__(self, text: str) -> str:
        return self.apply(text)


def default_pipeline(*, use_parsinorm: bool = False) -> NormalizationPipeline:
    """Create the default Persian normalization pipeline.

    Steps are ordered for correctness:
    1. (Optional) ParsiNorm speech-specific normalization
    2. Arabic->Persian chars (before any text comparison)
    3. ZWNJ normalization (standardize half-spaces)
    4. Remove diacritics (strip harakat)
    5. Number normalization (unify digit systems)
    6. Punctuation normalization (unify quote/punctuation styles)
    7. Collapse whitespace
    8. Strip leading/trailing whitespace

    Args:
        use_parsinorm: Explicitly enable ParsiNorm integration for speech-specific
            normalization (URL expansion, number-to-word, etc.). Raises ImportError
            if requested but not installed. Defaults to False for reproducible scoring.
    """
    steps: list[Callable[[str], str]] = []

    if use_parsinorm:
        from parsinorm import TextNormalizer  # type: ignore[import-untyped]

        normalizer = TextNormalizer()
        steps.append(normalizer.normalize)

    steps.extend([
        arabic_to_persian_chars,
        normalize_zwnj,
        remove_diacritics,
        normalize_numbers,
        normalize_punctuation,
        collapse_whitespace,
        strip_text,
    ])

    return NormalizationPipeline(steps)
