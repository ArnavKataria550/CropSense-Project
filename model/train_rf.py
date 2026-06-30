"""Random Forest training script for CropSense environmental confirmer.

Trains a RandomForestClassifier on synthetic environmental data
(data/synthetic_env.csv) to refine CNN predictions using environmental
context (NDVI, temperature, humidity).

Usage:
    python model/train_rf.py
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_PATH = "data/synthetic_env.csv"
OUTPUT_PATH = "model/rf_model.pkl"
N_ESTIMATORS = 100
RANDOM_STATE = 42
CV_FOLDS = 5
FEATURE_COLS = [
    "disease_prob",
    "nutrient_prob",
    "water_prob",
    "ndvi",
    "temp",
    "humidity",
]


def load_and_prepare_data(data_path: str) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """Load synthetic CSV and prepare feature matrix and labels.

    The temperature and humidity columns are normalized to [0, 1] range:
    - temp: min-max normalized with range [0, 60]
    - humidity: divided by 100

    Args:
        data_path: Path to synthetic_env.csv.

    Returns:
        Tuple of (feature_matrix, encoded_labels, label_encoder).
    """
    df = pd.read_csv(data_path)

    # Normalize environmental features per design.md §3.5
    df["temp"] = df["temp"] / 60.0
    df["humidity"] = df["humidity"] / 100.0

    X = df[FEATURE_COLS].values
    le = LabelEncoder()
    y = le.fit_transform(df["true_class"])

    return X, y, le


def train_and_evaluate(X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
    """Train Random Forest and evaluate with cross-validation.

    Args:
        X: Feature matrix of shape (n_samples, 6).
        y: Encoded label array of shape (n_samples,).

    Returns:
        Trained RandomForestClassifier instance.
    """
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
    )

    # 5-fold cross-validation
    cv_scores = cross_val_score(rf, X, y, cv=CV_FOLDS, scoring="accuracy")

    print(f"{'='*50}")
    print(f"RANDOM FOREST CROSS-VALIDATION RESULTS")
    print(f"{'='*50}")
    print(f"Folds: {CV_FOLDS}")
    print(f"Accuracy per fold: {[f'{s:.4f}' for s in cv_scores]}")
    print(f"Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Train on full dataset for final model
    rf.fit(X, y)
    train_acc = rf.score(X, y)
    print(f"Training Accuracy (full data): {train_acc:.4f}")

    return rf


def main() -> None:
    """Run the RF training pipeline."""
    print(f"Loading data from {DATA_PATH}...")
    X, y, le = load_and_prepare_data(DATA_PATH)
    print(f"  Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"  Classes: {list(le.classes_)}")

    print(f"\nTraining RandomForest (n_estimators={N_ESTIMATORS})...")
    rf = train_and_evaluate(X, y)

    # Save model
    joblib.dump(rf, OUTPUT_PATH)
    print(f"\nModel saved to: {OUTPUT_PATH}")

    # Save label encoder classes for reference
    print(f"Label classes order: {list(le.classes_)}")
    print("  (disease=0, nutrient=1, water=2)")


if __name__ == "__main__":
    main()
