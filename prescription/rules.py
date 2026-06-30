"""Prescription rule engine for CropSense.

This module contains the PRESCRIPTIONS dictionary mapping all 9 combinations
of (stress_class, severity_band) to ranked, actionable treatment plans for
farmers. It is a data file with a single lookup function — no business logic
beyond the dict access and low-confidence warning prepend.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LOW_CONFIDENCE_WARNING = {
    "rank": 0,
    "action": (
        "\u26a0\ufe0f Low confidence diagnosis. Verify with a field "
        "agronomist before acting."
    ),
    "timeframe": "Before taking any action",
}

# ---------------------------------------------------------------------------
# Prescription rules: (stress_class, severity_band) → list of actions
# ---------------------------------------------------------------------------
PRESCRIPTIONS: dict[tuple[str, str], list[dict]] = {
    # =========================================================================
    # DISEASE
    # =========================================================================
    ("disease", "CRITICAL"): [
        {
            "rank": 1,
            "action": (
                "Apply copper-based fungicide (e.g., Blitox 50 WP, 3g/L water) "
                "to all leaves including undersides."
            ),
            "timeframe": "Within 24 hours",
        },
        {
            "rank": 2,
            "action": (
                "Remove and destroy all visibly infected leaves. "
                "Do NOT compost them."
            ),
            "timeframe": "Within 24 hours",
        },
        {
            "rank": 3,
            "action": (
                "Improve air circulation by pruning dense canopy. "
                "Space plants to reduce humidity."
            ),
            "timeframe": "Within 3 days",
        },
        {
            "rank": 4,
            "action": (
                "Avoid overhead irrigation. Switch to drip irrigation "
                "to keep foliage dry."
            ),
            "timeframe": "Within 1 week",
        },
        {
            "rank": 5,
            "action": (
                "Contact your nearest Krishi Vigyan Kendra (KVK) "
                "for field-level diagnosis."
            ),
            "timeframe": "Immediately",
        },
    ],
    ("disease", "MODERATE"): [
        {
            "rank": 1,
            "action": (
                "Apply neem oil spray (5 mL/L water) as a preventive "
                "bio-fungicide on affected and adjacent plants."
            ),
            "timeframe": "Within 48 hours",
        },
        {
            "rank": 2,
            "action": (
                "Remove heavily spotted leaves and dispose in sealed bags "
                "away from the field."
            ),
            "timeframe": "Within 3 days",
        },
        {
            "rank": 3,
            "action": (
                "Reduce plant density by thinning to improve airflow "
                "and reduce leaf wetness duration."
            ),
            "timeframe": "Within 1 week",
        },
        {
            "rank": 4,
            "action": (
                "Monitor daily for spread. If more than 30% of leaves "
                "show symptoms within 3 days, escalate to chemical fungicide."
            ),
            "timeframe": "Ongoing for 1 week",
        },
    ],
    ("disease", "LOW"): [
        {
            "rank": 1,
            "action": (
                "Continue regular monitoring. Inspect leaves every 2-3 days "
                "for new spots or discoloration."
            ),
            "timeframe": "Ongoing",
        },
        {
            "rank": 2,
            "action": (
                "Ensure proper spacing between plants for adequate "
                "air circulation."
            ),
            "timeframe": "Within 1 week",
        },
        {
            "rank": 3,
            "action": (
                "Maintain balanced fertilization to strengthen plant "
                "natural disease resistance."
            ),
            "timeframe": "Next fertilization cycle",
        },
    ],
    # =========================================================================
    # NUTRIENT DEFICIENCY
    # =========================================================================
    ("nutrient", "CRITICAL"): [
        {
            "rank": 1,
            "action": (
                "Apply NPK 19-19-19 water-soluble fertilizer at 5g/L "
                "as foliar spray."
            ),
            "timeframe": "Within 24 hours",
        },
        {
            "rank": 2,
            "action": (
                "Test soil pH. Adjust to 6.0\u20136.8 using lime (if acidic) "
                "or sulfur (if alkaline)."
            ),
            "timeframe": "Within 3 days",
        },
        {
            "rank": 3,
            "action": (
                "Apply micronutrient mix (zinc sulfate 0.5%) as foliar spray "
                "if yellowing is interveinal."
            ),
            "timeframe": "Within 3 days",
        },
        {
            "rank": 4,
            "action": (
                "Ensure organic matter (compost/FYM) at 5 tonnes/hectare "
                "for nutrient retention."
            ),
            "timeframe": "Within 1 week",
        },
        {
            "rank": 5,
            "action": (
                "Contact your nearest Krishi Vigyan Kendra (KVK) "
                "for soil testing."
            ),
            "timeframe": "Immediately",
        },
    ],
    ("nutrient", "MODERATE"): [
        {
            "rank": 1,
            "action": (
                "Apply balanced NPK fertilizer (10-26-26 or 20-20-20) "
                "at recommended dose for your crop."
            ),
            "timeframe": "Within 3 days",
        },
        {
            "rank": 2,
            "action": (
                "Add organic mulch (straw, dried leaves) around plant base "
                "to improve soil nutrient retention."
            ),
            "timeframe": "Within 1 week",
        },
        {
            "rank": 3,
            "action": (
                "Check irrigation water quality \u2014 high salinity can block "
                "nutrient uptake even when soil nutrients are adequate."
            ),
            "timeframe": "Within 1 week",
        },
        {
            "rank": 4,
            "action": (
                "Monitor new leaf growth for colour improvement over the "
                "next 7\u201310 days. If no improvement, consider soil test."
            ),
            "timeframe": "Ongoing for 10 days",
        },
    ],
    ("nutrient", "LOW"): [
        {
            "rank": 1,
            "action": (
                "Maintain regular fertilization schedule as per crop "
                "recommendation chart."
            ),
            "timeframe": "Ongoing",
        },
        {
            "rank": 2,
            "action": (
                "Add vermicompost or well-rotted FYM during next "
                "soil preparation to build long-term fertility."
            ),
            "timeframe": "Next planting cycle",
        },
        {
            "rank": 3,
            "action": (
                "Monitor leaf colour weekly. Slight yellowing of older "
                "leaves may resolve with next scheduled fertilization."
            ),
            "timeframe": "Ongoing",
        },
    ],
    # =========================================================================
    # WATER STRESS
    # =========================================================================
    ("water", "CRITICAL"): [
        {
            "rank": 1,
            "action": (
                "Irrigate immediately with 40\u201350 mm of water. Use flood "
                "or drip irrigation depending on soil type."
            ),
            "timeframe": "Within 12 hours",
        },
        {
            "rank": 2,
            "action": (
                "Apply thick organic mulch (5\u20137 cm) around plant base "
                "to reduce further soil moisture loss."
            ),
            "timeframe": "Within 24 hours",
        },
        {
            "rank": 3,
            "action": (
                "Provide temporary shade using shade cloth (50% density) "
                "if temperature exceeds 40\u00b0C."
            ),
            "timeframe": "Within 24 hours",
        },
        {
            "rank": 4,
            "action": (
                "Reduce any ongoing fertilizer application \u2014 stressed "
                "roots cannot absorb nutrients effectively."
            ),
            "timeframe": "Immediately",
        },
        {
            "rank": 5,
            "action": (
                "Contact your nearest Krishi Vigyan Kendra (KVK) "
                "for irrigation scheduling advice."
            ),
            "timeframe": "Immediately",
        },
    ],
    ("water", "MODERATE"): [
        {
            "rank": 1,
            "action": (
                "Increase irrigation frequency. Apply 25\u201330 mm water "
                "every 2\u20133 days until soil moisture stabilizes."
            ),
            "timeframe": "Within 24 hours",
        },
        {
            "rank": 2,
            "action": (
                "Add mulch layer (3\u20135 cm straw or dried grass) to reduce "
                "evaporation from soil surface."
            ),
            "timeframe": "Within 3 days",
        },
        {
            "rank": 3,
            "action": (
                "Irrigate during early morning (before 8 AM) or late evening "
                "to minimize evaporation losses."
            ),
            "timeframe": "Ongoing",
        },
        {
            "rank": 4,
            "action": (
                "Check for soil compaction or drainage issues that may "
                "prevent water from reaching the root zone."
            ),
            "timeframe": "Within 1 week",
        },
    ],
    ("water", "LOW"): [
        {
            "rank": 1,
            "action": (
                "Maintain current irrigation schedule but monitor soil "
                "moisture levels at 15 cm depth."
            ),
            "timeframe": "Ongoing",
        },
        {
            "rank": 2,
            "action": (
                "Consider installing a simple tensiometer or soil moisture "
                "sensor for precise irrigation timing."
            ),
            "timeframe": "Within 2 weeks",
        },
        {
            "rank": 3,
            "action": (
                "Ensure mulch coverage is maintained to conserve existing "
                "soil moisture."
            ),
            "timeframe": "Ongoing",
        },
    ],
}


def get_prescription(
    stress_class: str,
    severity_band: str,
    low_confidence: bool = False,
) -> list[dict]:
    """Look up the prescription for a given stress class and severity band.

    Args:
        stress_class: One of "disease", "nutrient", "water".
        severity_band: One of "LOW", "MODERATE", "CRITICAL".
        low_confidence: If True, prepend a warning item advising the farmer
            to verify with an agronomist before acting (REQ-06-AC-05).

    Returns:
        Ordered list of prescription action dicts, each with keys:
        "rank", "action", "timeframe". If low_confidence is True, a warning
        item with rank 0 is prepended.
    """
    key = (stress_class, severity_band)
    actions = PRESCRIPTIONS.get(key, [])

    # Return a copy to avoid mutating the global dict
    result = list(actions)

    if low_confidence:
        result.insert(0, LOW_CONFIDENCE_WARNING)

    return result
