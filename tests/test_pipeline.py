"""End-to-end tests for the CropSense inference pipeline.

These tests mock external dependencies (GEE, weather, models) and verify
that the pipeline orchestrator produces valid DiagnosisResult objects with
expected field values and types.
"""

import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Mock heavy/optional dependencies if not installed
for mod_name in ["tensorflow", "tensorflow.keras", "tensorflow.keras.models", "ee"]:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = MagicMock()

from pipeline import DiagnosisResult, run_pipeline


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
SAMPLE_LEAF_PATH = os.path.join(FIXTURE_DIR, "sample_leaf.jpg")


def _create_mock_cnn_model():
    """Create a mock CNN model that returns plausible 3-class probabilities."""
    mock_model = MagicMock()
    # Simulate softmax output: high disease probability
    mock_model.predict.return_value = np.array([[0.75, 0.15, 0.10]])
    return mock_model


def _create_mock_rf_model():
    """Create a mock RF model that returns predict_proba output."""
    mock_model = MagicMock()
    # RF confirms disease as top class
    mock_model.predict_proba.return_value = np.array([[0.70, 0.18, 0.12]])
    return mock_model


def _get_sample_image_bytes() -> bytes:
    """Load the sample leaf fixture image as bytes."""
    if os.path.exists(SAMPLE_LEAF_PATH):
        with open(SAMPLE_LEAF_PATH, "rb") as f:
            return f.read()
    else:
        # Generate a minimal valid JPEG if fixture doesn't exist
        # This is a 1x1 pixel JPEG
        import cv2
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        img[:, :] = [34, 139, 34]  # Forest green color
        _, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestRunPipeline:
    """End-to-end pipeline tests with mocked models and external APIs."""

    @patch("pipeline.get_ndvi")
    @patch("pipeline.get_weather")
    def test_pipeline_returns_diagnosis_result(
        self, mock_weather, mock_ndvi
    ):
        """run_pipeline returns a DiagnosisResult instance."""
        mock_ndvi.return_value = 0.35
        mock_weather.return_value = {
            "temperature_2m": 32.0,
            "relative_humidity_2m": 75.0,
        }

        cnn_model = _create_mock_cnn_model()
        rf_model = _create_mock_rf_model()
        image_bytes = _get_sample_image_bytes()

        result = run_pipeline(
            image_bytes=image_bytes,
            lat=20.5,
            lon=78.9,
            cnn_model=cnn_model,
            rf_model=rf_model,
            ndvi_override=0.35,
            temp_override=32.0,
            humidity_override=75.0,
        )

        assert isinstance(result, DiagnosisResult)

    @patch("pipeline.get_ndvi")
    @patch("pipeline.get_weather")
    def test_stress_class_is_valid(self, mock_weather, mock_ndvi):
        """Result stress_class must be one of the three valid classes."""
        mock_ndvi.return_value = 0.35
        mock_weather.return_value = {
            "temperature_2m": 32.0,
            "relative_humidity_2m": 75.0,
        }

        cnn_model = _create_mock_cnn_model()
        rf_model = _create_mock_rf_model()
        image_bytes = _get_sample_image_bytes()

        result = run_pipeline(
            image_bytes=image_bytes,
            lat=20.5,
            lon=78.9,
            cnn_model=cnn_model,
            rf_model=rf_model,
            ndvi_override=0.35,
            temp_override=32.0,
            humidity_override=75.0,
        )

        valid_classes = {"disease", "nutrient", "water"}
        assert result.stress_class in valid_classes, (
            f"Invalid stress_class: {result.stress_class}"
        )

    @patch("pipeline.get_ndvi")
    @patch("pipeline.get_weather")
    def test_severity_band_is_valid(self, mock_weather, mock_ndvi):
        """Result severity_band must be LOW, MODERATE, or CRITICAL."""
        mock_ndvi.return_value = 0.35
        mock_weather.return_value = {
            "temperature_2m": 32.0,
            "relative_humidity_2m": 75.0,
        }

        cnn_model = _create_mock_cnn_model()
        rf_model = _create_mock_rf_model()
        image_bytes = _get_sample_image_bytes()

        result = run_pipeline(
            image_bytes=image_bytes,
            lat=20.5,
            lon=78.9,
            cnn_model=cnn_model,
            rf_model=rf_model,
            ndvi_override=0.35,
            temp_override=32.0,
            humidity_override=75.0,
        )

        valid_bands = {"LOW", "MODERATE", "CRITICAL"}
        assert result.severity_band in valid_bands, (
            f"Invalid severity_band: {result.severity_band}"
        )

    @patch("pipeline.get_ndvi")
    @patch("pipeline.get_weather")
    def test_prescriptions_has_at_least_3_items(
        self, mock_weather, mock_ndvi
    ):
        """Result prescriptions list must have at least 3 items."""
        mock_ndvi.return_value = 0.35
        mock_weather.return_value = {
            "temperature_2m": 32.0,
            "relative_humidity_2m": 75.0,
        }

        cnn_model = _create_mock_cnn_model()
        rf_model = _create_mock_rf_model()
        image_bytes = _get_sample_image_bytes()

        result = run_pipeline(
            image_bytes=image_bytes,
            lat=20.5,
            lon=78.9,
            cnn_model=cnn_model,
            rf_model=rf_model,
            ndvi_override=0.35,
            temp_override=32.0,
            humidity_override=75.0,
        )

        assert len(result.prescriptions) >= 3, (
            f"Expected at least 3 prescriptions, got {len(result.prescriptions)}"
        )

    @patch("pipeline.get_ndvi")
    @patch("pipeline.get_weather")
    def test_pipeline_with_env_fetch_failure(
        self, mock_weather, mock_ndvi
    ):
        """Pipeline handles env fetch failures gracefully with overrides."""
        mock_ndvi.return_value = None
        mock_weather.return_value = None

        cnn_model = _create_mock_cnn_model()
        rf_model = _create_mock_rf_model()
        image_bytes = _get_sample_image_bytes()

        # Provide overrides so pipeline can still complete
        result = run_pipeline(
            image_bytes=image_bytes,
            lat=20.5,
            lon=78.9,
            cnn_model=cnn_model,
            rf_model=rf_model,
            ndvi_override=0.4,
            temp_override=28.0,
            humidity_override=60.0,
        )

        assert isinstance(result, DiagnosisResult)
        assert result.stress_class in {"disease", "nutrient", "water"}
