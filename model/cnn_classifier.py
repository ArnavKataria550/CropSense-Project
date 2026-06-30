"""CNN inference wrapper for CropSense stress classification.

This module provides a thin wrapper around the loaded MobileNetV2 Keras model,
converting raw model output into a labeled probability dictionary over the
three stress classes (disease, nutrient, water).
"""

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES = ["disease", "nutrient", "water"]
PROB_SUM_TOLERANCE = 1e-5


def predict_stress(image_tensor: np.ndarray, model) -> dict:
    """Run CNN inference on a preprocessed image tensor.

    Calls the Keras model's predict method and returns a dictionary mapping
    each stress class to its predicted probability. Validates that output
    probabilities sum to approximately 1.0.

    Args:
        image_tensor: Preprocessed float32 numpy array of shape
            (1, 224, 224, 3) with values in [0.0, 1.0].
        model: Loaded Keras model with softmax output of size 3.

    Returns:
        Dictionary with keys "disease", "nutrient", "water" and float
        probability values that sum to 1.0.

    Raises:
        AssertionError: If predicted probabilities do not sum to ~1.0
            (within tolerance of 1e-5).
    """
    # Run inference
    predictions = model.predict(image_tensor, verbose=0)[0]

    # Build result dictionary
    result = {
        CLASS_NAMES[i]: float(predictions[i])
        for i in range(len(CLASS_NAMES))
    }

    # Validate softmax output sums to ~1.0
    prob_sum = sum(result.values())
    assert abs(prob_sum - 1.0) < PROB_SUM_TOLERANCE, (
        f"CNN probabilities sum to {prob_sum:.6f}, expected ~1.0"
    )

    return result
