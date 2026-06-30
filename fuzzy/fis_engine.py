"""Mamdani Fuzzy Inference System for CropSense severity estimation.

This module combines CNN confidence, RF confidence, and NDVI into a single
stress severity score [0–100] using scikit-fuzzy's control system. The FIS
uses triangular and trapezoidal membership functions with 8 configurable rules
and centroid defuzzification.
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEVERITY_LOW_THRESHOLD = 40
SEVERITY_CRITICAL_THRESHOLD = 70

# ---------------------------------------------------------------------------
# Universe variables
# ---------------------------------------------------------------------------
# Input: CNN confidence [0.0, 1.0]
cnn_confidence = ctrl.Antecedent(np.linspace(0, 1, 101), "cnn_confidence")

# Input: RF confidence [0.0, 1.0]
rf_confidence = ctrl.Antecedent(np.linspace(0, 1, 101), "rf_confidence")

# Input: NDVI [-1.0, 1.0]
ndvi = ctrl.Antecedent(np.linspace(-1, 1, 201), "ndvi")

# Output: Stress severity [0, 100]
stress_severity = ctrl.Consequent(np.linspace(0, 100, 101), "stress_severity")

# ---------------------------------------------------------------------------
# Membership functions — CNN confidence
# ---------------------------------------------------------------------------
cnn_confidence["low"] = fuzz.trimf(cnn_confidence.universe, [0, 0, 0.5])
cnn_confidence["medium"] = fuzz.trimf(cnn_confidence.universe, [0.3, 0.5, 0.7])
cnn_confidence["high"] = fuzz.trimf(cnn_confidence.universe, [0.5, 1.0, 1.0])

# ---------------------------------------------------------------------------
# Membership functions — RF confidence
# ---------------------------------------------------------------------------
rf_confidence["low"] = fuzz.trimf(rf_confidence.universe, [0, 0, 0.5])
rf_confidence["medium"] = fuzz.trimf(rf_confidence.universe, [0.3, 0.5, 0.7])
rf_confidence["high"] = fuzz.trimf(rf_confidence.universe, [0.5, 1.0, 1.0])

# ---------------------------------------------------------------------------
# Membership functions — NDVI
# ---------------------------------------------------------------------------
ndvi["stressed"] = fuzz.trapmf(ndvi.universe, [-1, -1, 0.1, 0.3])
ndvi["moderate"] = fuzz.trimf(ndvi.universe, [0.2, 0.4, 0.6])
ndvi["healthy"] = fuzz.trapmf(ndvi.universe, [0.5, 0.7, 1, 1])

# ---------------------------------------------------------------------------
# Membership functions — Stress severity (output)
# ---------------------------------------------------------------------------
stress_severity["low"] = fuzz.trimf(stress_severity.universe, [0, 0, 40])
stress_severity["moderate"] = fuzz.trimf(stress_severity.universe, [30, 50, 70])
stress_severity["critical"] = fuzz.trimf(stress_severity.universe, [60, 100, 100])

# ---------------------------------------------------------------------------
# Fuzzy rules (configurable list per REQ-05-AC-05)
# ---------------------------------------------------------------------------
RULES = [
    # R1: High CNN + High RF + Stressed NDVI → CRITICAL
    ctrl.Rule(
        cnn_confidence["high"] & rf_confidence["high"] & ndvi["stressed"],
        stress_severity["critical"],
    ),
    # R2: High CNN + High RF + Moderate NDVI → MODERATE
    ctrl.Rule(
        cnn_confidence["high"] & rf_confidence["high"] & ndvi["moderate"],
        stress_severity["moderate"],
    ),
    # R3: High CNN + Medium RF → MODERATE
    ctrl.Rule(
        cnn_confidence["high"] & rf_confidence["medium"],
        stress_severity["moderate"],
    ),
    # R4: Medium CNN + Medium RF → MODERATE
    ctrl.Rule(
        cnn_confidence["medium"] & rf_confidence["medium"],
        stress_severity["moderate"],
    ),
    # R5: Low CNN OR Low RF → LOW
    ctrl.Rule(
        cnn_confidence["low"] | rf_confidence["low"],
        stress_severity["low"],
    ),
    # R6: High CNN + Healthy NDVI → LOW (possible misclassification)
    ctrl.Rule(
        cnn_confidence["high"] & ndvi["healthy"],
        stress_severity["low"],
    ),
    # R7: Medium CNN + Stressed NDVI → MODERATE
    ctrl.Rule(
        cnn_confidence["medium"] & ndvi["stressed"],
        stress_severity["moderate"],
    ),
    # R8: High CNN + High RF + Healthy NDVI → LOW
    ctrl.Rule(
        cnn_confidence["high"] & rf_confidence["high"] & ndvi["healthy"],
        stress_severity["low"],
    ),
]

# ---------------------------------------------------------------------------
# Control system (built once at module load)
# ---------------------------------------------------------------------------
_control_system = ctrl.ControlSystem(RULES)
_simulation = ctrl.ControlSystemSimulation(_control_system)


def compute_severity(
    cnn_top_prob: float,
    rf_top_prob: float,
    ndvi_value: float,
) -> float:
    """Compute stress severity score using fuzzy inference.

    Feeds CNN confidence, RF confidence, and NDVI into the Mamdani FIS
    and returns a defuzzified severity score using the centroid method.

    Args:
        cnn_top_prob: Top-class probability from CNN output [0.0, 1.0].
        rf_top_prob: Top-class probability from RF output [0.0, 1.0].
        ndvi_value: NDVI value for the field location [-1.0, 1.0].

    Returns:
        Stress severity score as a float in [0, 100].
    """
    # Clamp inputs to valid ranges
    cnn_top_prob = float(np.clip(cnn_top_prob, 0.0, 1.0))
    rf_top_prob = float(np.clip(rf_top_prob, 0.0, 1.0))
    ndvi_value = float(np.clip(ndvi_value, -1.0, 1.0))

    # Set inputs
    _simulation.input["cnn_confidence"] = cnn_top_prob
    _simulation.input["rf_confidence"] = rf_top_prob
    _simulation.input["ndvi"] = ndvi_value

    # Compute (centroid defuzzification is the default)
    _simulation.compute()

    # Extract output, clamp to [0, 100]
    severity = float(_simulation.output["stress_severity"])
    severity = max(0.0, min(100.0, severity))

    return severity


def get_severity_band(severity: float) -> str:
    """Map a numeric severity score to a categorical band.

    Args:
        severity: Stress severity score in [0, 100].

    Returns:
        One of "LOW", "MODERATE", or "CRITICAL".
    """
    if severity < SEVERITY_LOW_THRESHOLD:
        return "LOW"
    elif severity <= SEVERITY_CRITICAL_THRESHOLD:
        return "MODERATE"
    else:
        return "CRITICAL"
