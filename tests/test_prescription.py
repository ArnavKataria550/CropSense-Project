"""Unit tests for the CropSense prescription engine.

Tests verify completeness of all 9 (class, band) combinations, presence
of KVK contact for CRITICAL severity, low-confidence warning prepend,
and correct dict structure of all action items.
"""

import pytest

from prescription.rules import PRESCRIPTIONS, get_prescription


# All valid stress classes and severity bands
STRESS_CLASSES = ["disease", "nutrient", "water"]
SEVERITY_BANDS = ["LOW", "MODERATE", "CRITICAL"]


class TestPrescriptionCompleteness:
    """Tests that all 9 combinations exist and return non-empty lists."""

    @pytest.mark.parametrize("stress_class", STRESS_CLASSES)
    @pytest.mark.parametrize("severity_band", SEVERITY_BANDS)
    def test_all_combinations_return_non_empty_list(
        self, stress_class: str, severity_band: str
    ):
        """Every (class, band) combination must return a non-empty list."""
        result = get_prescription(stress_class, severity_band)
        assert len(result) > 0, (
            f"Empty prescription for ({stress_class}, {severity_band})"
        )

    @pytest.mark.parametrize("stress_class", STRESS_CLASSES)
    @pytest.mark.parametrize("severity_band", SEVERITY_BANDS)
    def test_all_combinations_have_at_least_3_actions(
        self, stress_class: str, severity_band: str
    ):
        """Each combination must have 3-5 actions."""
        result = get_prescription(stress_class, severity_band)
        assert len(result) >= 3, (
            f"Only {len(result)} actions for ({stress_class}, {severity_band}), "
            f"expected at least 3"
        )


class TestCriticalKVKContact:
    """Tests that CRITICAL prescriptions include KVK contact."""

    @pytest.mark.parametrize("stress_class", STRESS_CLASSES)
    def test_critical_includes_kvk_contact(self, stress_class: str):
        """All CRITICAL prescriptions must include a KVK contact action."""
        result = get_prescription(stress_class, "CRITICAL")
        actions_text = " ".join(item["action"] for item in result)
        assert "Krishi Vigyan Kendra" in actions_text or "KVK" in actions_text, (
            f"CRITICAL prescription for {stress_class} missing KVK contact"
        )


class TestLowConfidenceWarning:
    """Tests for the low-confidence warning prepend behavior."""

    def test_low_confidence_prepends_warning(self):
        """When low_confidence=True, a rank-0 warning is prepended."""
        result = get_prescription("disease", "MODERATE", low_confidence=True)
        assert result[0]["rank"] == 0, "First item should have rank 0 (warning)"
        assert "Low confidence" in result[0]["action"]

    def test_normal_confidence_no_warning(self):
        """When low_confidence=False, no warning is prepended."""
        result = get_prescription("disease", "MODERATE", low_confidence=False)
        assert result[0]["rank"] != 0, (
            "First item should NOT be a warning when confidence is normal"
        )

    def test_low_confidence_warning_increases_list_length(self):
        """Low confidence adds one extra item to the list."""
        normal = get_prescription("water", "LOW", low_confidence=False)
        with_warning = get_prescription("water", "LOW", low_confidence=True)
        assert len(with_warning) == len(normal) + 1


class TestActionDictStructure:
    """Tests that all action dicts have required keys."""

    @pytest.mark.parametrize("stress_class", STRESS_CLASSES)
    @pytest.mark.parametrize("severity_band", SEVERITY_BANDS)
    def test_all_actions_have_required_keys(
        self, stress_class: str, severity_band: str
    ):
        """Every action dict must have keys: rank, action, timeframe."""
        result = get_prescription(stress_class, severity_band)
        required_keys = {"rank", "action", "timeframe"}
        for item in result:
            assert required_keys.issubset(item.keys()), (
                f"Action item missing keys. Has: {item.keys()}, "
                f"needs: {required_keys}"
            )
