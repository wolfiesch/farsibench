"""Shared test fixtures for FarsiBench."""

from __future__ import annotations

import pytest


@pytest.fixture
def sample_farsi_text() -> str:
    """Sample Farsi text for testing."""
    return "این یک متن آزمایشی به زبان فارسی است"


@pytest.fixture
def sample_farsi_with_arabic() -> str:
    """Farsi text with Arabic character variants."""
    return "كتاب يك ة"  # Arabic kaf, yeh, teh marbuta


@pytest.fixture
def sample_farsi_with_diacritics() -> str:
    """Farsi text with diacritical marks."""
    return "کِتابْ فارسی"  # Kasrah on kaf, Sukun on beh


@pytest.fixture
def sample_farsi_with_persian_digits() -> str:
    """Farsi text with Persian digits."""
    return "۱۲۳ و ٤٥٦"  # Persian digits and Arabic-Indic digits
