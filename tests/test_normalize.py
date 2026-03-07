"""Tests for Persian text normalization pipeline."""

from __future__ import annotations

from farsibench.normalize.common import collapse_whitespace, normalize_punctuation, strip_text
from farsibench.normalize.persian import (
    arabic_to_persian_chars,
    normalize_numbers,
    normalize_zwnj,
    remove_diacritics,
)
from farsibench.normalize.pipeline import NormalizationPipeline, default_pipeline


class TestArabicToPersianChars:
    def test_arabic_yeh_to_persian(self):
        assert arabic_to_persian_chars("يك") == "یک"

    def test_arabic_kaf_to_persian(self):
        assert arabic_to_persian_chars("كتاب") == "کتاب"

    def test_teh_marbuta_to_heh(self):
        assert arabic_to_persian_chars("ة") == "ه"

    def test_alef_maksura_to_yeh(self):
        assert arabic_to_persian_chars("على") == "علی"

    def test_mixed_text(self):
        # Arabic kaf + yeh -> Persian kaf + yeh
        assert arabic_to_persian_chars("كتاب يك") == "کتاب یک"

    def test_already_persian(self):
        text = "این یک متن فارسی است"
        assert arabic_to_persian_chars(text) == text

    def test_empty_string(self):
        assert arabic_to_persian_chars("") == ""


class TestRemoveDiacritics:
    def test_remove_kasrah(self):
        assert remove_diacritics("کِتاب") == "کتاب"

    def test_remove_sukun(self):
        assert remove_diacritics("کتابْ") == "کتاب"

    def test_remove_fathah(self):
        assert remove_diacritics("کَتاب") == "کتاب"

    def test_remove_shadda(self):
        assert remove_diacritics("مُحَمَّد") == "محمد"

    def test_no_diacritics(self):
        text = "سلام دنیا"
        assert remove_diacritics(text) == text

    def test_multiple_diacritics(self):
        assert remove_diacritics("کِتابْ فارسی") == "کتاب فارسی"


class TestNormalizeNumbers:
    def test_persian_digits(self):
        assert normalize_numbers("۱۲۳") == "123"

    def test_arabic_indic_digits(self):
        assert normalize_numbers("٤٥٦") == "456"

    def test_mixed_digits(self):
        assert normalize_numbers("۱۲۳ و ٤٥٦") == "123 و 456"

    def test_western_digits_unchanged(self):
        assert normalize_numbers("123") == "123"

    def test_mixed_with_text(self):
        assert normalize_numbers("سال ۱۴۰۲") == "سال 1402"


class TestNormalizeZwnj:
    def test_space_around_zwnj(self):
        # Space before/after ZWNJ should be removed
        assert normalize_zwnj("می \u200C روم") == "می\u200Cروم"

    def test_mi_prefix_space(self):
        # "می روم" should become "می‌روم"
        assert normalize_zwnj("می روم") == "می\u200Cروم"

    def test_nemi_prefix_space(self):
        assert normalize_zwnj("نمی دانم") == "نمی\u200Cدانم"

    def test_existing_zwnj_preserved(self):
        text = "می\u200Cروم"
        assert normalize_zwnj(text) == text


class TestNormalizePunctuation:
    def test_guillemets(self):
        assert normalize_punctuation("\u00ABسلام\u00BB") == '"سلام"'

    def test_arabic_question_mark(self):
        assert normalize_punctuation("آیا\u061F") == "آیا?"

    def test_arabic_comma(self):
        assert normalize_punctuation("یک\u060C دو") == "یک, دو"

    def test_smart_quotes(self):
        assert normalize_punctuation("\u201Ctext\u201D") == '"text"'


class TestCollapseWhitespace:
    def test_multiple_spaces(self):
        assert collapse_whitespace("hello   world") == "hello world"

    def test_tabs_and_newlines(self):
        assert collapse_whitespace("hello\t\n  world") == "hello world"

    def test_single_space(self):
        assert collapse_whitespace("hello world") == "hello world"


class TestStripText:
    def test_leading_trailing(self):
        assert strip_text("  hello  ") == "hello"

    def test_no_strip_needed(self):
        assert strip_text("hello") == "hello"


class TestDefaultPipeline:
    def test_full_normalization(self):
        pipeline = default_pipeline()
        # Arabic chars + diacritics + Persian digits + extra spaces
        input_text = "  كتابِ ۱۲۳  \u00ABيك\u00BB  "
        result = pipeline(input_text)
        assert result == 'کتاب 123 "یک"'

    def test_idempotent(self):
        pipeline = default_pipeline()
        text = "این یک متن فارسی است"
        first = pipeline(text)
        second = pipeline(first)
        assert first == second

    def test_empty_string(self):
        pipeline = default_pipeline()
        assert pipeline("") == ""


class TestCustomPipeline:
    def test_custom_steps(self):
        pipeline = NormalizationPipeline([str.lower, str.strip])
        assert pipeline("  HELLO  ") == "hello"

    def test_add_chaining(self):
        pipeline = NormalizationPipeline()
        pipeline.add(str.lower).add(str.strip)
        assert pipeline("  HELLO  ") == "hello"

    def test_empty_pipeline(self):
        pipeline = NormalizationPipeline()
        assert pipeline("hello") == "hello"
