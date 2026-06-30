"""Random Forest inference wrapper for CropSense environmental confirmation.

This module refines the CNN's stress classification by incorporating
environmental context (NDVI, temperature, humidity) through a trained
Random Forest model.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES = ["disease", "nutrient", "water"]
TEMP_MAX = 60.0
HUMIDITY_MAX = 100.0


def confirm_stress(
    cnn_probs: dict,
    ndvi: float,
    temp: float,
    humidity: float,
    rf_model,
) -> dict:
    """Refine stress classification using environmental data via Random Forest.

    Constructs a 6-feature vector from CNN probabilities and normalized
    environmental inputs, then runs RF inference to produce a refined
    probability distribution.

    Feature vector (per design.md §3.5):
        [cnn_disease_prob, cnn_nutrient_prob, cnn_water_prob,
         ndvi, temp_normalized, humidity_normalized]

    Args:
        cnn_probs: CNN output dictionary with keys "disease", "nutrient",
            "water" and float probability values.
        ndvi: NDVI value in range [-1.0, 1.0].
        temp: Temperature in degrees Celsius (0–60).
        humidity: Relative humidity percentage (0–100).
        rf_model: Trained scikit-learn RandomForestClassifier.

    Returns:
        Dictionary with keys "disease", "nutrient", "water" and float
        probability values from RF predict_proba.
    """
    # Build 6-feature vector with normalized environmental inputs
    features = [
        cnn_probs["disease"],
        cnn_probs["nutrient"],
        cnn_probs["water"],
        ndvi,
        temp / TEMP_MAX,
        humidity / HUMIDITY_MAX,
    ]

    # Run RF inference — predict_proba returns shape (1, n_classes)
    rf_probs = rf_model.predict_proba([features])[0]

    # Map to class names
    # RF classes are in alphabetical order: disease, nutrient, water
    result = {
        CLASS_NAMES[i]: float(rf_probs[i])
        for i in range(len(CLASS_NAMES))
    }

    return result
