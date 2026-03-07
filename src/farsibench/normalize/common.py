"""Common (language-agnostic) text normalization functions."""

from __future__ import annotations

import re

# Punctuation normalization mappings
_PUNCTUATION_MAP = str.maketrans({
    "\u00AB": '"',  # Left guillemet
    "\u00BB": '"',  # Right guillemet
    "\u060C": ",",  # Arabic comma
    "\u061B": ";",  # Arabic semicolon
    "\u061F": "?",  # Arabic question mark
    "\u066B": ".",  # Arabic decimal separator
    "\u066C": ",",  # Arabic thousands separator
    "\u2018": "'",  # Left single quote
    "\u2019": "'",  # Right single quote
    "\u201C": '"',  # Left double quote
    "\u201D": '"',  # Right double quote
    "\u2026": "...",  # Ellipsis
})

_MULTI_SPACE = re.compile(r"\s+")


def normalize_punctuation(text: str) -> str:
    """Unify quote styles and Persian/Arabic punctuation to ASCII equivalents."""
    return text.translate(_PUNCTUATION_MAP)


def collapse_whitespace(text: str) -> str:
    """Collapse multiple whitespace characters into a single space."""
    return _MULTI_SPACE.sub(" ", text)


def strip_text(text: str) -> str:
    """Remove leading/trailing whitespace."""
    return text.strip()
