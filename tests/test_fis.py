"""Unit tests for the CropSense Fuzzy Inference System.

Tests verify that the FIS produces expected severity scores for known
input combinations and that outputs are always within valid ranges.
"""

import pytest

from fuzzy.fis_engine import compute_severity, get_severity_band


class TestComputeSeverity:
    """Tests for the compute_severity function."""

    def test_high_cnn_high_rf_low_ndvi_returns_critical(self):
        """High confidence from both models + stressed NDVI → severity > 70."""
        severity = compute_severity(
            cnn_top_prob=0.9,
            rf_top_prob=0.9,
            ndvi_value=0.1,
        )
        assert severity > 70, (
            f"Expected severity > 70 for high confidence + stressed NDVI, "
            f"got {severity:.2f}"
        )

    def test_low_cnn_returns_low_severity(self):
        """Low CNN confidence → severity < 40."""
        severity = compute_severity(
            cnn_top_prob=0.3,
            rf_top_prob=0.3,
            ndvi_value=0.4,
        )
        assert severity < 40, (
            f"Expected severity < 40 for low CNN confidence, got {severity:.2f}"
        )

    def test_output_always_in_valid_range(self):
        """FIS output must always be in [0, 100] for any valid inputs."""
        test_cases = [
            (0.0, 0.0, -1.0),
            (1.0, 1.0, 1.0),
            (0.5, 0.5, 0.0),
            (0.9, 0.1, 0.8),
            (0.1, 0.9, -0.5),
            (0.7, 0.7, 0.3),
        ]
        for cnn, rf, ndvi in test_cases:
            severity = compute_severity(cnn, rf, ndvi)
            assert 0 <= severity <= 100, (
                f"Severity {severity:.2f} out of [0, 100] range "
                f"for inputs cnn={cnn}, rf={rf}, ndvi={ndvi}"
            )

    def test_medium_cnn_medium_rf_moderate_ndvi(self):
        """Medium confidence + moderate NDVI → moderate severity range."""
        severity = compute_severity(
            cnn_top_prob=0.5,
            rf_top_prob=0.5,
            ndvi_value=0.4,
        )
        # Should be in moderate range or close to it
        assert 20 <= severity <= 80, (
            f"Expected moderate-range severity, got {severity:.2f}"
        )


class TestGetSeverityBand:
    """Tests for the get_severity_band function."""

    def test_low_band(self):
        """Score of 25 → LOW."""
        assert get_severity_band(25) == "LOW"

    def test_moderate_band(self):
        """Score of 55 → MODERATE."""
        assert get_severity_band(55) == "MODERATE"

    def test_critical_band(self):
        """Score of 85 → CRITICAL."""
        assert get_severity_band(85) == "CRITICAL"

    def test_boundary_low_moderate(self):
        """Score of exactly 40 → MODERATE (threshold is < 40 for LOW)."""
        assert get_severity_band(40) == "MODERATE"

    def test_boundary_moderate_critical(self):
        """Score of exactly 70 → MODERATE (threshold is > 70 for CRITICAL)."""
        assert get_severity_band(70) == "MODERATE"

    def test_zero_is_low(self):
        """Score of 0 → LOW."""
        assert get_severity_band(0) == "LOW"

    def test_hundred_is_critical(self):
        """Score of 100 → CRITICAL."""
        assert get_severity_band(100) == "CRITICAL"
