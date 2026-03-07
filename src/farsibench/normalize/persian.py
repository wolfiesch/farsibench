"""Persian-specific text normalization functions."""

from __future__ import annotations

import re

# Arabic -> Persian character mappings
_ARABIC_TO_PERSIAN = str.maketrans({
    "\u064A": "\u06CC",  # Arabic yeh -> Persian yeh
    "\u0643": "\u06A9",  # Arabic kaf -> Persian kaf
    "\u0629": "\u0647",  # Arabic teh marbuta -> Persian heh
    "\u0649": "\u06CC",  # Arabic alef maksura -> Persian yeh
    "\u06C0": "\u0647\u0654",  # heh with hamza above -> heh + hamza
})

# Diacritics (harakat) to remove
_DIACRITICS = re.compile(
    "["
    "\u064B"  # Fathatan
    "\u064C"  # Dammatan
    "\u064D"  # Kasratan
    "\u064E"  # Fathah
    "\u064F"  # Dammah
    "\u0650"  # Kasrah
    "\u0651"  # Shadda
    "\u0652"  # Sukun
    "\u0670"  # Superscript Alef
    "\u0653"  # Maddah above
    "\u0654"  # Hamza above
    "\u0655"  # Hamza below
    "]+"
)

# Persian digits -> Arabic-Indic digits -> Western digits
_PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# ZWNJ normalization patterns
_ZWNJ = "\u200C"
_SPACE_AROUND_ZWNJ = re.compile(rf"\s*{_ZWNJ}\s*")
# Common Persian prefixes/suffixes that use ZWNJ
_MI_PREFIX = re.compile(r"می\s+(?=\S)")
_NEMI_PREFIX = re.compile(r"نمی\s+(?=\S)")


def arabic_to_persian_chars(text: str) -> str:
    """Convert Arabic-specific characters to their Persian equivalents."""
    return text.translate(_ARABIC_TO_PERSIAN)


def remove_diacritics(text: str) -> str:
    """Remove Arabic/Persian diacritical marks (harakat)."""
    return _DIACRITICS.sub("", text)


def normalize_numbers(text: str) -> str:
    """Normalize Persian and Arabic-Indic digits to Western digits."""
    return text.translate(_PERSIAN_DIGITS).translate(_ARABIC_DIGITS)


def normalize_zwnj(text: str) -> str:
    """Standardize ZWNJ (half-space) usage.

    Removes spaces around ZWNJ and normalizes common prefix patterns.
    The goal is consistent representation, not linguistic correctness.
    """
    # Clean up spaces around existing ZWNJs
    text = _SPACE_AROUND_ZWNJ.sub(_ZWNJ, text)
    # Normalize "می " + verb to "می‌" + verb (ZWNJ form)
    text = _MI_PREFIX.sub(f"می{_ZWNJ}", text)
    text = _NEMI_PREFIX.sub(f"نمی{_ZWNJ}", text)
    return text
