"""Generate synthetic environmental dataset for Random Forest training.

This script produces 2,000 rows of synthetic sensor + CNN probability data
using agronomic rules. The output is saved to data/synthetic_env.csv and used
to train the Random Forest environmental confirmer model.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NUM_SAMPLES = 2000
NOISE_STD = 0.05
RANDOM_SEED = 42
OUTPUT_PATH = "data/synthetic_env.csv"

# Class distribution: roughly equal thirds
CLASSES = ["disease", "nutrient", "water"]


def generate_disease_sample(rng: np.random.Generator) -> dict:
    """Generate a single synthetic sample where the true class is 'disease'.

    Args:
        rng: NumPy random generator instance.

    Returns:
        Dictionary with feature columns and true_class label.
    """
    # Disease: high disease prob, low-moderate NDVI, warm & humid
    disease_prob = rng.uniform(0.55, 0.95)
    nutrient_prob = rng.uniform(0.02, 0.25)
    water_prob = 1.0 - disease_prob - nutrient_prob
    water_prob = max(water_prob, 0.01)
    # Renormalize
    total = disease_prob + nutrient_prob + water_prob
    disease_prob /= total
    nutrient_prob /= total
    water_prob /= total

    ndvi = rng.uniform(0.15, 0.50)
    temp = rng.uniform(25.0, 38.0)
    humidity = rng.uniform(60.0, 95.0)

    return {
        "disease_prob": disease_prob,
        "nutrient_prob": nutrient_prob,
        "water_prob": water_prob,
        "ndvi": ndvi,
        "temp": temp,
        "humidity": humidity,
        "true_class": "disease",
    }


def generate_nutrient_sample(rng: np.random.Generator) -> dict:
    """Generate a single synthetic sample where the true class is 'nutrient'.

    Args:
        rng: NumPy random generator instance.

    Returns:
        Dictionary with feature columns and true_class label.
    """
    # Nutrient deficiency: high nutrient prob, moderate NDVI, moderate temp
    nutrient_prob = rng.uniform(0.50, 0.90)
    disease_prob = rng.uniform(0.02, 0.25)
    water_prob = 1.0 - disease_prob - nutrient_prob
    water_prob = max(water_prob, 0.01)
    total = disease_prob + nutrient_prob + water_prob
    disease_prob /= total
    nutrient_prob /= total
    water_prob /= total

    ndvi = rng.uniform(0.25, 0.55)
    temp = rng.uniform(20.0, 32.0)
    humidity = rng.uniform(40.0, 70.0)

    return {
        "disease_prob": disease_prob,
        "nutrient_prob": nutrient_prob,
        "water_prob": water_prob,
        "ndvi": ndvi,
        "temp": temp,
        "humidity": humidity,
        "true_class": "nutrient",
    }


def generate_water_sample(rng: np.random.Generator) -> dict:
    """Generate a single synthetic sample where the true class is 'water'.

    Args:
        rng: NumPy random generator instance.

    Returns:
        Dictionary with feature columns and true_class label.
    """
    # Water stress: high water prob, low NDVI, high temp, low humidity
    water_prob = rng.uniform(0.50, 0.90)
    disease_prob = rng.uniform(0.02, 0.20)
    nutrient_prob = 1.0 - disease_prob - water_prob
    nutrient_prob = max(nutrient_prob, 0.01)
    total = disease_prob + nutrient_prob + water_prob
    disease_prob /= total
    nutrient_prob /= total
    water_prob /= total

    ndvi = rng.uniform(0.05, 0.35)
    temp = rng.uniform(30.0, 50.0)
    humidity = rng.uniform(10.0, 40.0)

    return {
        "disease_prob": disease_prob,
        "nutrient_prob": nutrient_prob,
        "water_prob": water_prob,
        "ndvi": ndvi,
        "temp": temp,
        "humidity": humidity,
        "true_class": "water",
    }


def add_noise(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add Gaussian noise to all float columns for realism.

    Args:
        df: DataFrame with synthetic samples.
        rng: NumPy random generator instance.

    Returns:
        DataFrame with noise added, probabilities re-clamped to valid ranges.
    """
    float_cols = ["disease_prob", "nutrient_prob", "water_prob", "ndvi", "temp", "humidity"]
    for col in float_cols:
        noise = rng.normal(0, NOISE_STD, size=len(df))
        df[col] = df[col] + noise

    # Clamp probability columns to [0, 1] and re-normalize
    prob_cols = ["disease_prob", "nutrient_prob", "water_prob"]
    df[prob_cols] = df[prob_cols].clip(lower=0.01)
    row_sums = df[prob_cols].sum(axis=1)
    for col in prob_cols:
        df[col] = df[col] / row_sums

    # Clamp environmental columns to valid ranges
    df["ndvi"] = df["ndvi"].clip(-1.0, 1.0)
    df["temp"] = df["temp"].clip(0.0, 60.0)
    df["humidity"] = df["humidity"].clip(0.0, 100.0)

    return df


def main() -> None:
    """Generate the full synthetic dataset and save to CSV."""
    rng = np.random.default_rng(RANDOM_SEED)
    samples_per_class = NUM_SAMPLES // len(CLASSES)

    generators = {
        "disease": generate_disease_sample,
        "nutrient": generate_nutrient_sample,
        "water": generate_water_sample,
    }

    rows = []
    for cls in CLASSES:
        gen_fn = generators[cls]
        for _ in range(samples_per_class):
            rows.append(gen_fn(rng))

    # Fill remaining samples (if NUM_SAMPLES not divisible by 3)
    remaining = NUM_SAMPLES - len(rows)
    for i in range(remaining):
        cls = CLASSES[i % len(CLASSES)]
        rows.append(generators[cls](rng))

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    df = add_noise(df, rng)

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df)} samples → {OUTPUT_PATH}")
    print(f"Class distribution:\n{df['true_class'].value_counts()}")


if __name__ == "__main__":
    main()
