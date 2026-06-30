"""Build an architecture-correct (UNTRAINED) CNN placeholder model.

WARNING: This produces a model with the correct MobileNetV2 architecture and
input/output shapes per design.md §3.2, but the classification head is randomly
initialized. Predictions are NOT meaningful. This exists only so the app and
pipeline can run end-to-end before the real model is trained in Colab via
model/train_cnn.py. Replace model/cnn_model.h5 with the trained model.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2

IMG_SIZE = 224
NUM_CLASSES = 3
FREEZE_LAYERS = 100
OUTPUT_PATH = "model/cnn_model.h5"


def build_model() -> Model:
    """Build MobileNetV2 with the CropSense classification head."""
    try:
        base_model = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
        )
    except Exception:
        # Fall back to random init if ImageNet weights can't be downloaded
        base_model = MobileNetV2(
            weights=None,
            include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
        )

    for layer in base_model.layers[:FREEZE_LAYERS]:
        layer.trainable = False

    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    model = build_model()
    model.save(OUTPUT_PATH)
    print(f"Saved UNTRAINED placeholder model to {OUTPUT_PATH}")
    print(f"Total params: {model.count_params():,}")
