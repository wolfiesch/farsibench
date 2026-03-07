"""Tests for WER/CER/BLEU metric computations."""

from __future__ import annotations

import pytest

from farsibench.metrics.transcription import compute_cer, compute_wer
from farsibench.metrics.translation import compute_bleu, compute_chrf


class TestWER:
    def test_perfect_match(self):
        ref = "این یک متن است"
        assert compute_wer(ref, ref) == 0.0

    def test_completely_wrong(self):
        ref = "سلام دنیا"
        hyp = "خداحافظ ماه"
        wer = compute_wer(ref, hyp)
        assert wer == 1.0

    def test_one_word_error(self):
        ref = "این یک متن است"
        hyp = "این دو متن است"
        wer = compute_wer(ref, hyp)
        assert 0.0 < wer < 1.0
        assert wer == pytest.approx(0.25, abs=0.01)  # 1 substitution / 4 words

    def test_empty_reference(self):
        assert compute_wer("", "") == 0.0
        assert compute_wer("", "something") == 1.0

    def test_normalization_helps(self):
        # Arabic yeh vs Persian yeh - should be 0 WER after normalization
        ref = "يك كتاب"  # Arabic chars
        hyp = "یک کتاب"  # Persian chars
        assert compute_wer(ref, hyp, normalize=True) == 0.0
        # Without normalization, they differ
        assert compute_wer(ref, hyp, normalize=False) > 0.0

    def test_diacritics_normalization(self):
        ref = "کِتاب"
        hyp = "کتاب"
        assert compute_wer(ref, hyp, normalize=True) == 0.0


class TestCER:
    def test_perfect_match(self):
        ref = "سلام"
        assert compute_cer(ref, ref) == 0.0

    def test_one_char_error(self):
        ref = "سلام"
        hyp = "سلاب"
        cer = compute_cer(ref, hyp)
        assert 0.0 < cer < 1.0

    def test_empty_reference(self):
        assert compute_cer("", "") == 0.0
        assert compute_cer("", "x") == 1.0

    def test_cer_lower_than_wer_for_minor_errors(self):
        ref = "این یک متن آزمایشی است"
        hyp = "این یک متن آزمایشا است"  # One char difference in one word
        wer = compute_wer(ref, hyp)
        cer = compute_cer(ref, hyp)
        # CER should be lower since it's a single character error
        assert cer < wer


class TestBLEU:
    def test_perfect_match(self):
        ref = "the book is on the table"
        bleu = compute_bleu(ref, ref)
        assert bleu > 90.0  # Not exactly 100 due to brevity penalty edge cases

    def test_completely_different(self):
        ref = "the book is on the table"
        hyp = "walking through forests at midnight"
        bleu = compute_bleu(hyp, ref)
        assert bleu < 5.0

    def test_partial_overlap(self):
        ref = "the book is on the table"
        hyp = "the book was on a table"
        bleu = compute_bleu(hyp, ref)
        assert 10.0 < bleu < 80.0


class TestChrF:
    def test_perfect_match(self):
        ref = "the book is on the table"
        chrf = compute_chrf(ref, ref)
        assert chrf > 90.0

    def test_completely_different(self):
        ref = "the book is on the table"
        hyp = "xyz abc 123"
        chrf = compute_chrf(hyp, ref)
        assert chrf < 20.0

    def test_chrf_more_robust_than_bleu(self):
        # chrF++ handles character-level overlap better
        ref = "transliteration test"
        hyp = "transliterations tests"
        bleu = compute_bleu(hyp, ref)
        chrf = compute_chrf(hyp, ref)
        # chrF++ should give higher score for near-matches
        assert chrf > bleu
