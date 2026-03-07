"""Tests for dataset loaders."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from farsibench.datasets import get_loader
from farsibench.datasets.fleurs import FleursLoader
from farsibench.models import DatasetTier


class TestDatasetRegistry:
    def test_get_fleurs(self):
        loader = get_loader("fleurs")
        assert isinstance(loader, FleursLoader)

    def test_get_unknown_raises(self):
        try:
            get_loader("nonexistent")
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "nonexistent" in str(e)

    def test_case_insensitive(self):
        loader = get_loader("FLEURS")
        assert isinstance(loader, FleursLoader)


class TestFleursLoader:
    def test_properties(self):
        loader = FleursLoader()
        assert loader.name == "FLEURS Persian"
        assert loader.tier == DatasetTier.TIER_0
        assert loader.has_english is True
        assert loader.disk_size_gb == 2.0

    def test_load_with_mock_hf(self, tmp_path):
        """Test FLEURS loading with mocked HuggingFace datasets."""
        # Create mock Persian dataset
        mock_fa = [
            {
                "id": 1,
                "transcription": "این یک متن است",
                "audio": {
                    "array": np.zeros(16000, dtype=np.float32),
                    "sampling_rate": 16000,
                },
            },
            {
                "id": 2,
                "transcription": "متن دوم",
                "audio": {
                    "array": np.zeros(8000, dtype=np.float32),
                    "sampling_rate": 16000,
                },
            },
        ]

        # Create mock English dataset
        mock_en = [
            {"id": 1, "transcription": "This is a text"},
            {"id": 2, "transcription": "Second text"},
        ]

        def mock_load_dataset(name, lang, split, cache_dir, **kwargs):
            if lang == "fa_ir":
                return mock_fa
            return mock_en

        loader = FleursLoader()
        with patch("farsibench.datasets.fleurs.load_dataset", side_effect=mock_load_dataset):
            samples = loader.load(tmp_path, max_samples=None)

        assert len(samples) == 2
        assert samples[0].id == "fleurs_1"
        assert samples[0].farsi_text == "این یک متن است"
        assert samples[0].english_text == "This is a text"
        assert samples[0].dataset == "fleurs"
        assert samples[0].duration_seconds == 1.0  # 16000 samples / 16000 Hz
        assert samples[0].audio_path.exists()

    def test_load_with_max_samples(self, tmp_path):
        """Test max_samples limiting."""
        mock_fa = [
            {
                "id": i,
                "transcription": f"متن {i}",
                "audio": {
                    "array": np.zeros(16000, dtype=np.float32),
                    "sampling_rate": 16000,
                },
            }
            for i in range(10)
        ]
        mock_en = [{"id": i, "transcription": f"Text {i}"} for i in range(10)]

        def mock_load_dataset(name, lang, split, cache_dir, **kwargs):
            if lang == "fa_ir":
                return mock_fa
            return mock_en

        loader = FleursLoader()
        with patch("farsibench.datasets.fleurs.load_dataset", side_effect=mock_load_dataset):
            samples = loader.load(tmp_path, max_samples=3)

        assert len(samples) == 3

    def test_missing_english_skipped(self, tmp_path):
        """Samples without English matches are skipped."""
        mock_fa = [
            {
                "id": 1,
                "transcription": "متن",
                "audio": {
                    "array": np.zeros(16000, dtype=np.float32),
                    "sampling_rate": 16000,
                },
            },
            {
                "id": 99,  # No English match
                "transcription": "بدون ترجمه",
                "audio": {
                    "array": np.zeros(16000, dtype=np.float32),
                    "sampling_rate": 16000,
                },
            },
        ]
        mock_en = [{"id": 1, "transcription": "Text"}]

        def mock_load_dataset(name, lang, split, cache_dir, **kwargs):
            if lang == "fa_ir":
                return mock_fa
            return mock_en

        loader = FleursLoader()
        with patch("farsibench.datasets.fleurs.load_dataset", side_effect=mock_load_dataset):
            samples = loader.load(tmp_path)

        assert len(samples) == 1
        assert samples[0].id == "fleurs_1"


class TestDatasetLoaderABC:
    def test_has_english_by_tier(self):
        loader = FleursLoader()
        assert loader.has_english is True  # Tier 0
