"""CropSense inference pipeline orchestrator.

This module ties together all six inference stages into a single
`run_pipeline` function that takes raw image bytes and GPS coordinates,
runs CNN → environmental fetch → RF → FIS → prescription lookup, and
returns a structured DiagnosisResult dataclass.
"""

from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
import tensorflow as tf

from fuzzy.fis_engine import compute_severity, get_severity_band
from model.cnn_classifier import predict_stress
from model.rf_confirmer import confirm_stress
from prescription.rules import get_prescription
from utils.gee_ndvi import get_ndvi
from utils.image import preprocess_image
from utils.weather import get_weather

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CNN_MODEL_PATH = "model/cnn_model.h5"
RF_MODEL_PATH = "model/rf_model.pkl"
LOW_CONFIDENCE_THRESHOLD = 0.55
DEFAULT_NDVI = 0.4
DEFAULT_TEMP = 28.0
DEFAULT_HUMIDITY = 60.0


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass
class DiagnosisResult:
    """Structured output of the CropSense inference pipeline.

    Attributes:
        stress_class: Predicted stress type ("disease", "nutrient", "water").
        cnn_probs: CNN probability distribution over stress classes.
        rf_probs: RF probability distribution over stress classes.
        ndvi: NDVI value used for diagnosis.
        severity_score: FIS output in [0, 100].
        severity_band: "LOW", "MODERATE", or "CRITICAL".
        low_confidence: True if CNN top probability < 0.55.
        prescriptions: Ranked list of action dicts.
    """

    stress_class: str
    cnn_probs: dict
    rf_probs: dict
    ndvi: float
    severity_score: float
    severity_band: str
    low_confidence: bool
    prescriptions: list[dict]


# ---------------------------------------------------------------------------
# Model loading (called once via st.cache_resource in app.py)
# ---------------------------------------------------------------------------
def load_models() -> tuple:
    """Load CNN and RF models from disk.

    Returns:
        Tuple of (cnn_model, rf_model).
    """
    cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
    rf_model = joblib.load(RF_MODEL_PATH)
    return cnn_model, rf_model


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------
def run_pipeline(
    image_bytes: bytes,
    lat: float,
    lon: float,
    cnn_model,
    rf_model,
    ndvi_override: Optional[float] = None,
    temp_override: Optional[float] = None,
    humidity_override: Optional[float] = None,
) -> DiagnosisResult:
    """Execute the full CropSense inference pipeline.

    Stages:
        1. Preprocess image → tensor
        2. CNN inference → 3-class stress probabilities
        3. Fetch NDVI from GEE (or use override/default)
        4. Fetch weather from Open-Meteo (or use override/default)
        5. RF inference → refined probabilities
        6. Determine top stress class
        7. FIS → severity score
        8. Map severity to band
        9. Determine low-confidence flag
        10. Look up prescription
        11. Return DiagnosisResult

    Args:
        image_bytes: Raw image bytes from file upload.
        lat: Latitude of the field location.
        lon: Longitude of the field location.
        cnn_model: Loaded Keras CNN model.
        rf_model: Loaded scikit-learn RF model.
        ndvi_override: Manual NDVI value (skips GEE fetch if provided).
        temp_override: Manual temperature in °C (skips weather fetch).
        humidity_override: Manual humidity in % (skips weather fetch).

    Returns:
        DiagnosisResult with all pipeline outputs.

    Raises:
        ValueError: If image preprocessing fails.
        RuntimeError: If a critical pipeline stage fails unexpectedly.
    """
    # Stage 1: Image preprocessing
    try:
        image_tensor = preprocess_image(image_bytes)
    except Exception as e:
        print(f"[ERROR] Stage 1 (image preprocessing) failed: {e}")
        raise ValueError(f"Image preprocessing failed: {e}") from e

    # Stage 2: CNN inference
    try:
        cnn_probs = predict_stress(image_tensor, cnn_model)
    except Exception as e:
        print(f"[ERROR] Stage 2 (CNN inference) failed: {e}")
        raise RuntimeError(f"CNN inference failed: {e}") from e

    # Stage 3: Fetch NDVI
    try:
        if ndvi_override is not None:
            ndvi_value = ndvi_override
        else:
            ndvi_value = get_ndvi(lat, lon)
            if ndvi_value is None:
                ndvi_value = DEFAULT_NDVI
                print("[WARNING] NDVI fetch failed, using default value.")
    except Exception as e:
        print(f"[ERROR] Stage 3 (NDVI fetch) failed: {e}")
        ndvi_value = DEFAULT_NDVI

    # Stage 4: Fetch weather
    try:
        if temp_override is not None and humidity_override is not None:
            temp = temp_override
            humidity = humidity_override
        else:
            weather = get_weather(lat, lon)
            if weather is not None:
                temp = weather["temperature_2m"]
                humidity = weather["relative_humidity_2m"]
            else:
                temp = temp_override if temp_override is not None else DEFAULT_TEMP
                humidity = (
                    humidity_override
                    if humidity_override is not None
                    else DEFAULT_HUMIDITY
                )
                print("[WARNING] Weather fetch failed, using defaults/overrides.")
    except Exception as e:
        print(f"[ERROR] Stage 4 (weather fetch) failed: {e}")
        temp = temp_override if temp_override is not None else DEFAULT_TEMP
        humidity = (
            humidity_override if humidity_override is not None else DEFAULT_HUMIDITY
        )

    # Stage 5: RF inference
    try:
        rf_probs = confirm_stress(cnn_probs, ndvi_value, temp, humidity, rf_model)
    except Exception as e:
        print(f"[ERROR] Stage 5 (RF inference) failed: {e}")
        # Fall back to CNN probs if RF fails
        rf_probs = dict(cnn_probs)

    # Stage 6: Determine top stress class from CNN
    stress_class = max(cnn_probs, key=cnn_probs.get)

    # Stage 7: Compute severity via FIS
    try:
        cnn_top_prob = cnn_probs[stress_class]
        rf_top_prob = rf_probs[stress_class]
        severity_score = compute_severity(cnn_top_prob, rf_top_prob, ndvi_value)
    except Exception as e:
        print(f"[ERROR] Stage 7 (FIS computation) failed: {e}")
        # Default to moderate severity on FIS failure
        severity_score = 50.0

    # Stage 8: Map severity to band
    severity_band = get_severity_band(severity_score)

    # Stage 9: Low confidence flag
    cnn_top_prob = cnn_probs[stress_class]
    low_confidence = cnn_top_prob < LOW_CONFIDENCE_THRESHOLD

    # Stage 10: Get prescription
    try:
        prescriptions = get_prescription(stress_class, severity_band, low_confidence)
    except Exception as e:
        print(f"[ERROR] Stage 10 (prescription lookup) failed: {e}")
        prescriptions = []

    # Stage 11: Assemble result
    return DiagnosisResult(
        stress_class=stress_class,
        cnn_probs=cnn_probs,
        rf_probs=rf_probs,
        ndvi=ndvi_value,
        severity_score=severity_score,
        severity_band=severity_band,
        low_confidence=low_confidence,
        prescriptions=prescriptions,
    )
