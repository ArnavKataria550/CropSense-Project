"""Image preprocessing utilities for CropSense CNN inference.

This module handles the conversion of raw image bytes (from Streamlit
file_uploader) into a normalized tensor suitable for MobileNetV2 input.
"""

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGET_SIZE = (224, 224)
NORMALIZATION_FACTOR = 255.0


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Convert raw image bytes to a preprocessed tensor for CNN inference.

    Processing steps:
        1. Decode bytes → OpenCV BGR image
        2. Resize to 224×224 using INTER_AREA (optimal for downscaling)
        3. Convert BGR → RGB
        4. Normalize pixel values to [0.0, 1.0]
        5. Add batch dimension → shape (1, 224, 224, 3)

    Args:
        image_bytes: Raw image bytes from file upload (JPG, PNG, or WEBP).

    Returns:
        Float32 numpy array of shape (1, 224, 224, 3) with values in [0.0, 1.0].

    Raises:
        ValueError: If the image cannot be decoded from the provided bytes.
    """
    # Decode bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Failed to decode image from provided bytes.")

    # Resize to target dimensions
    img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    # Convert BGR (OpenCV default) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Normalize to [0, 1] range
    img = img.astype(np.float32) / NORMALIZATION_FACTOR

    # Add batch dimension: (224, 224, 3) → (1, 224, 224, 3)
    tensor = np.expand_dims(img, axis=0)

    return tensor
