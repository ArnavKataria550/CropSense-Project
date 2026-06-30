"""MobileNetV2 fine-tuning script for CropSense 3-class stress classification.

This script fine-tunes a MobileNetV2 model (pretrained on ImageNet) on the
PlantVillage dataset, remapping the original 38 classes to 3 stress categories
(disease, nutrient, water) using data/label_map.json.

Usage (Google Colab recommended):
    python model/train_cnn.py --data_dir ~/datasets/plantvillage/ \
        --epochs 30 --batch_size 32 --lr 1e-4 --output model/cnn_model.h5
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import f1_score, classification_report

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMG_SIZE = 224
NUM_CLASSES = 3
CLASS_NAMES = ["disease", "nutrient", "water"]
LABEL_MAP_PATH = "data/label_map.json"
FREEZE_LAYERS = 100


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training configuration.

    Returns:
        Namespace with data_dir, epochs, batch_size, lr, and output path.
    """
    parser = argparse.ArgumentParser(description="Train CropSense CNN model")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to PlantVillage dataset root directory")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Number of training epochs (default: 30)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Training batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate (default: 1e-4)")
    parser.add_argument("--output", type=str, default="model/cnn_model.h5",
                        help="Output model file path (default: model/cnn_model.h5)")
    return parser.parse_args()


def _normalize_name(name: str) -> str:
    """Normalize a class folder name for tolerant matching.

    Lowercases the name and collapses any run of non-alphanumeric characters
    (underscores, spaces, parentheses, etc.) into a single space. This lets
    folder names like "Tomato___Early_blight" and "Tomato_Early_blight" match.

    Args:
        name: Raw folder or class name.

    Returns:
        Normalized comparison key.
    """
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def load_label_map(label_map_path: str) -> dict[str, str]:
    """Load and invert the label map from JSON, keyed by normalized name.

    Args:
        label_map_path: Path to the label_map.json file.

    Returns:
        Dictionary mapping a NORMALIZED original class name to its CropSense
        stress category (disease/nutrient/water).
    """
    with open(label_map_path, "r") as f:
        mapping = json.load(f)

    # Invert and normalize: {normalized_original_class: stress_category}
    inverted = {}
    for stress_class, original_classes in mapping.items():
        for orig in original_classes:
            inverted[_normalize_name(orig)] = stress_class
    return inverted


def reorganize_dataset(data_dir: str, label_map: dict[str, str], output_dir: str) -> str:
    """Reorganize a PlantVillage dataset into a 3-class directory structure.

    Walks the dataset (up to 2 levels deep) and creates symlinks from each
    matched class folder into disease/, nutrient/, or water/ subdirectories
    for Keras ImageDataGenerator compatibility. Matching is done on normalized
    names so underscore/format differences between dataset versions do not
    cause silent failures.

    Args:
        data_dir: Path to the original PlantVillage dataset root.
        label_map: Mapping from NORMALIZED original class name to stress class.
        output_dir: Path to create the reorganized structure.

    Returns:
        Path to the reorganized dataset root.

    Raises:
        RuntimeError: If no class folders match the label map (helps the user
            diagnose a wrong --data_dir or an incompatible dataset).
    """
    os.makedirs(output_dir, exist_ok=True)
    for class_name in CLASS_NAMES:
        os.makedirs(os.path.join(output_dir, class_name), exist_ok=True)

    data_path = Path(data_dir)

    # Collect candidate class directories at depth 1 and depth 2.
    candidates = []
    for child in data_path.iterdir():
        if child.is_dir():
            candidates.append(child)
            for grandchild in child.iterdir():
                if grandchild.is_dir():
                    candidates.append(grandchild)

    matched = []
    skipped = []
    for class_dir in candidates:
        key = _normalize_name(class_dir.name)
        if key in label_map:
            stress_class = label_map[key]
            dest_dir = os.path.join(output_dir, stress_class, class_dir.name)
            if not os.path.exists(dest_dir):
                os.symlink(str(class_dir.resolve()), dest_dir)
            matched.append((class_dir.name, stress_class))
        else:
            skipped.append(class_dir.name)

    # Report what matched so the user can see coverage per stress class.
    print(f"  Matched {len(matched)} class folders:")
    for class_name in CLASS_NAMES:
        names = [n for n, c in matched if c == class_name]
        print(f"    {class_name}: {len(names)} folders")
    if skipped:
        print(f"  Skipped {len(skipped)} unmatched folders (first 10): "
              f"{skipped[:10]}")

    if not matched:
        raise RuntimeError(
            "No class folders matched the label map. Check that --data_dir "
            "points at the folder that DIRECTLY contains the class subfolders "
            "(e.g. 'Tomato___Early_blight/'), and that the dataset's class "
            "names are covered by data/label_map.json."
        )

    return output_dir


def build_model(learning_rate: float) -> Model:
    """Build MobileNetV2 model with custom classification head.

    Architecture:
        MobileNetV2 (frozen first 100 layers) → GlobalAveragePooling2D
        → Dense(128, relu) → Dropout(0.3) → Dense(3, softmax)

    Args:
        learning_rate: Learning rate for Adam optimizer.

    Returns:
        Compiled Keras Model ready for training.
    """
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )

    # Freeze first N layers
    for layer in base_model.layers[:FREEZE_LAYERS]:
        layer.trainable = False
    for layer in base_model.layers[FREEZE_LAYERS:]:
        layer.trainable = True

    # Custom head
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_data_generators(
    data_dir: str, batch_size: int
) -> tuple[ImageDataGenerator, ImageDataGenerator]:
    """Create training and validation data generators with augmentation.

    Args:
        data_dir: Path to reorganized 3-class dataset.
        batch_size: Batch size for generators.

    Returns:
        Tuple of (train_generator, val_generator).
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        horizontal_flip=True,
        rotation_range=20,
        brightness_range=[0.8, 1.2],
        validation_split=0.2,
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        classes=CLASS_NAMES,
        shuffle=True,
        follow_links=True,
    )

    val_gen = val_datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        classes=CLASS_NAMES,
        shuffle=False,
        follow_links=True,
    )

    return train_gen, val_gen


def evaluate_model(model: Model, val_gen) -> None:
    """Evaluate model and print metrics.

    Args:
        model: Trained Keras model.
        val_gen: Validation data generator.
    """
    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes[: len(y_pred)]

    # Macro F1
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    per_class_f1 = f1_score(y_true, y_pred, average=None)

    print(f"\n{'='*50}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"Macro F1-Score: {macro_f1:.4f}")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"  {cls} F1: {per_class_f1[i]:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))


def main() -> None:
    """Run the full training pipeline."""
    args = parse_args()

    print(f"Loading label map from {LABEL_MAP_PATH}...")
    label_map = load_label_map(LABEL_MAP_PATH)
    print(f"  Mapped {len(label_map)} original classes → {NUM_CLASSES} stress categories")

    # Reorganize dataset
    reorg_dir = os.path.join(os.path.dirname(args.data_dir.rstrip("/")), "cropsense_3class")
    print(f"Reorganizing dataset into {reorg_dir}...")
    reorganize_dataset(args.data_dir, label_map, reorg_dir)

    # Create generators
    print(f"Creating data generators (batch_size={args.batch_size})...")
    train_gen, val_gen = create_data_generators(reorg_dir, args.batch_size)
    print(f"  Training samples: {train_gen.samples}")
    print(f"  Validation samples: {val_gen.samples}")

    # Build model
    print(f"Building MobileNetV2 model (lr={args.lr})...")
    model = build_model(args.lr)
    print(f"  Total params: {model.count_params():,}")
    trainable = sum(
        tf.keras.backend.count_params(w) for w in model.trainable_weights
    )
    print(f"  Trainable params: {trainable:,}")

    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            args.output,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # Train
    print(f"\nStarting training for {args.epochs} epochs...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # Final evaluation
    final_val_acc = max(history.history["val_accuracy"])
    print(f"\nBest Validation Accuracy: {final_val_acc:.4f}")
    evaluate_model(model, val_gen)

    # Save final model
    model.save(args.output)
    print(f"\nModel saved to: {args.output}")


if __name__ == "__main__":
    main()
