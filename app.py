"""CropSense — Crop Health Diagnosis Streamlit Application.

This is the main entry point for the CropSense web app. It provides a
single-page interface with three sections: leaf image upload, field
information input, and diagnosis results display.
"""

import streamlit as st
import plotly.graph_objects as go

from pipeline import DiagnosisResult, load_models, run_pipeline
from utils.gee_ndvi import get_ndvi
from utils.weather import get_weather

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CropSense",
    page_icon="\U0001f33f",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state keys
# ---------------------------------------------------------------------------
STATE_DIAGNOSIS_RESULT = "diagnosis_result"
STATE_NDVI_FETCHED = "ndvi_fetched"
STATE_WEATHER_FETCHED = "weather_fetched"
STATE_IMAGE_BYTES = "image_bytes"

# Initialize session state
if STATE_DIAGNOSIS_RESULT not in st.session_state:
    st.session_state[STATE_DIAGNOSIS_RESULT] = None
if STATE_NDVI_FETCHED not in st.session_state:
    st.session_state[STATE_NDVI_FETCHED] = None
if STATE_WEATHER_FETCHED not in st.session_state:
    st.session_state[STATE_WEATHER_FETCHED] = None
if STATE_IMAGE_BYTES not in st.session_state:
    st.session_state[STATE_IMAGE_BYTES] = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_FILE_SIZE_BYTES = 10_000_000
INDIA_CENTER_LAT = 20.5937
INDIA_CENTER_LON = 78.9629

# ---------------------------------------------------------------------------
# Mobile responsive CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Responsive columns for mobile */
    @media (max-width: 768px) {
        .stColumns > div {
            flex: 100% !important;
            max-width: 100% !important;
        }
        .stImage > img {
            max-width: 100% !important;
        }
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
    }
    /* Severity badges */
    .severity-critical {
        background-color: #FF4444;
        color: white;
        padding: 4px 12px;
        border-radius: 4px;
        font-weight: bold;
    }
    .severity-moderate {
        background-color: #FFA000;
        color: white;
        padding: 4px 12px;
        border-radius: 4px;
        font-weight: bold;
    }
    .severity-low {
        background-color: #4CAF50;
        color: white;
        padding: 4px 12px;
        border-radius: 4px;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------


@st.cache_resource
def _load_models():
    """Load CNN and RF models once at app startup."""
    return load_models()


# Load models
try:
    cnn_model, rf_model = _load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(
        f"Failed to load models. Ensure model/cnn_model.h5 and "
        f"model/rf_model.pkl exist. Error: {e}"
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("\U0001f33f CropSense \u2014 Crop Health Diagnosis")
st.markdown(
    "*Multi-stress AI diagnosis for your field. Upload a leaf photo, "
    "provide your location, and get actionable treatment advice.*"
)

# ===========================================================================
# SECTION 1: Upload Leaf Image
# ===========================================================================
st.container()
st.header("1. Upload Leaf Image")

uploaded_file = st.file_uploader(
    "Upload a leaf photo",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, JPEG, PNG, WEBP. Max size: 10 MB.",
)

if uploaded_file is not None:
    # Read bytes and validate size
    file_bytes = uploaded_file.read()

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        st.error("Image too large. Please upload a file under 10 MB.")
        st.session_state[STATE_IMAGE_BYTES] = None
    else:
        st.session_state[STATE_IMAGE_BYTES] = file_bytes
        # Display thumbnail
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(file_bytes, caption="Uploaded leaf", width=250)
        with col2:
            st.success(
                f"Image loaded ({len(file_bytes) / 1024:.1f} KB). "
                f"Ready for diagnosis."
            )

st.divider()

# ===========================================================================
# SECTION 2: Field Information
# ===========================================================================
st.container()
st.header("2. Field Information")

col_lat, col_lon = st.columns(2)
with col_lat:
    latitude = st.number_input(
        "Latitude",
        min_value=-90.0,
        max_value=90.0,
        value=INDIA_CENTER_LAT,
        step=0.0001,
        format="%.4f",
    )
with col_lon:
    longitude = st.number_input(
        "Longitude",
        min_value=-180.0,
        max_value=180.0,
        value=INDIA_CENTER_LON,
        step=0.0001,
        format="%.4f",
    )

# Fetch environmental data button
if st.button("Fetch Environmental Data", type="secondary"):
    with st.spinner("Fetching satellite and weather data..."):
        # Fetch NDVI
        ndvi_result = get_ndvi(latitude, longitude)
        st.session_state[STATE_NDVI_FETCHED] = ndvi_result

        # Fetch weather
        weather_result = get_weather(latitude, longitude)
        st.session_state[STATE_WEATHER_FETCHED] = weather_result

# Display NDVI result
ndvi_fetched = st.session_state[STATE_NDVI_FETCHED]
weather_fetched = st.session_state[STATE_WEATHER_FETCHED]

env_col1, env_col2, env_col3 = st.columns(3)

# Determine NDVI display
ndvi_value = None
temp_value = None
humidity_value = None

if ndvi_fetched is not None:
    ndvi_value = ndvi_fetched
    # Determine NDVI label
    if ndvi_fetched < 0.2:
        ndvi_label = "Stressed"
    elif ndvi_fetched < 0.5:
        ndvi_label = "Moderate"
    else:
        ndvi_label = "Healthy"
    with env_col1:
        st.metric("NDVI", f"{ndvi_fetched:.3f}", ndvi_label)
else:
    with env_col1:
        st.info("NDVI not fetched. Use slider below or click Fetch.")

if weather_fetched is not None:
    temp_value = weather_fetched["temperature_2m"]
    humidity_value = weather_fetched["relative_humidity_2m"]
    with env_col2:
        st.metric("Temperature", f"{temp_value:.1f} \u00b0C")
    with env_col3:
        st.metric("Humidity", f"{humidity_value:.0f} %")
else:
    with env_col2:
        st.info("Weather not fetched. Use sliders below or click Fetch.")

# Manual override sliders (shown when auto-fetch hasn't succeeded)
st.markdown("**Manual environmental inputs** (used if auto-fetch is unavailable):")
manual_col1, manual_col2, manual_col3 = st.columns(3)

with manual_col1:
    manual_ndvi = st.slider(
        "NDVI (manual)",
        min_value=-1.0,
        max_value=1.0,
        value=0.4,
        step=0.01,
    )
with manual_col2:
    manual_temp = st.slider(
        "Temperature \u00b0C (manual)",
        min_value=0.0,
        max_value=60.0,
        value=28.0,
        step=0.5,
    )
with manual_col3:
    manual_humidity = st.slider(
        "Humidity % (manual)",
        min_value=0.0,
        max_value=100.0,
        value=60.0,
        step=1.0,
    )

st.divider()

# Diagnosis button
diagnosis_disabled = st.session_state[STATE_IMAGE_BYTES] is None or not models_loaded

if st.session_state[STATE_IMAGE_BYTES] is None:
    st.warning("Leaf image is required to run diagnosis.")

run_button = st.button(
    "\U0001f50d Run Diagnosis",
    type="primary",
    disabled=diagnosis_disabled,
)

# ===========================================================================
# Diagnosis execution
# ===========================================================================
if run_button and st.session_state[STATE_IMAGE_BYTES] is not None:
    # Determine which env values to use (auto-fetched takes priority)
    use_ndvi = ndvi_value if ndvi_value is not None else manual_ndvi
    use_temp = temp_value if temp_value is not None else manual_temp
    use_humidity = humidity_value if humidity_value is not None else manual_humidity

    with st.status("Running diagnosis...", expanded=True) as status:
        st.write("Analyzing leaf image...")
        st.write("Fetching satellite data...")
        st.write("Running fuzzy analysis...")
        st.write("Generating prescription...")

        try:
            result = run_pipeline(
                image_bytes=st.session_state[STATE_IMAGE_BYTES],
                lat=latitude,
                lon=longitude,
                cnn_model=cnn_model,
                rf_model=rf_model,
                ndvi_override=use_ndvi,
                temp_override=use_temp,
                humidity_override=use_humidity,
            )
            st.session_state[STATE_DIAGNOSIS_RESULT] = result
            status.update(label="Diagnosis complete!", state="complete")
        except Exception as e:
            st.session_state[STATE_DIAGNOSIS_RESULT] = None
            status.update(label="Diagnosis failed", state="error")
            st.error("Diagnosis failed. Please try again.")

# ===========================================================================
# SECTION 3: Diagnosis Results
# ===========================================================================
diagnosis_result = st.session_state[STATE_DIAGNOSIS_RESULT]

if diagnosis_result is not None:
    st.divider()
    st.header("3. Diagnosis & Prescription")

    # Low confidence warning
    if diagnosis_result.low_confidence:
        st.warning(
            "\u26a0\ufe0f Low confidence prediction. The CNN's top-class "
            "probability is below 55%. Consider verifying with a field "
            "agronomist."
        )

    # Stress class and severity badges
    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        # Color-coded stress class display
        class_display = diagnosis_result.stress_class.capitalize()
        if diagnosis_result.stress_class == "disease":
            st.error(f"Stress Type: **{class_display}**")
        elif diagnosis_result.stress_class == "nutrient":
            st.warning(f"Stress Type: **{class_display} Deficiency**")
        else:
            st.info(f"Stress Type: **{class_display} Stress**")

    with result_col2:
        band = diagnosis_result.severity_band
        if band == "CRITICAL":
            st.error(f"Severity: **{band}**")
        elif band == "MODERATE":
            st.warning(f"Severity: **{band}**")
        else:
            st.success(f"Severity: **{band}**")

    with result_col3:
        st.metric(
            "FIS Severity Score",
            f"{diagnosis_result.severity_score:.1f} / 100",
        )

    # Confidence bar chart (CNN vs RF)
    st.subheader("Confidence Comparison")

    classes = ["Disease", "Nutrient", "Water"]
    cnn_vals = [
        diagnosis_result.cnn_probs["disease"],
        diagnosis_result.cnn_probs["nutrient"],
        diagnosis_result.cnn_probs["water"],
    ]
    rf_vals = [
        diagnosis_result.rf_probs["disease"],
        diagnosis_result.rf_probs["nutrient"],
        diagnosis_result.rf_probs["water"],
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                name="CNN",
                x=classes,
                y=cnn_vals,
                marker_color="#1976D2",
            ),
            go.Bar(
                name="Random Forest",
                x=classes,
                y=rf_vals,
                marker_color="#388E3C",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        yaxis_title="Probability",
        yaxis_range=[0, 1],
        height=350,
        margin=dict(l=40, r=40, t=40, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Prescription list
    st.subheader("\U0001f4cb Prescription Plan")

    if diagnosis_result.prescriptions:
        for item in diagnosis_result.prescriptions:
            rank = item["rank"]
            action = item["action"]
            timeframe = item["timeframe"]

            if rank == 0:
                # Low confidence warning item
                st.markdown(f"> {action}")
            else:
                st.markdown(
                    f"**{rank}.** {action} \u2014 *{timeframe}*"
                )
    else:
        st.info("No prescriptions available for this combination.")

    # Export report button
    st.subheader("Export")

    report_lines = [
        "=" * 50,
        "CROPSENSE DIAGNOSIS REPORT",
        "=" * 50,
        "",
        f"Stress Type:     {diagnosis_result.stress_class.capitalize()}",
        f"Severity Band:   {diagnosis_result.severity_band}",
        f"Severity Score:  {diagnosis_result.severity_score:.1f} / 100",
        f"NDVI:            {diagnosis_result.ndvi:.3f}",
        f"Low Confidence:  {'Yes' if diagnosis_result.low_confidence else 'No'}",
        "",
        "CNN Probabilities:",
        f"  Disease:  {diagnosis_result.cnn_probs['disease']:.4f}",
        f"  Nutrient: {diagnosis_result.cnn_probs['nutrient']:.4f}",
        f"  Water:    {diagnosis_result.cnn_probs['water']:.4f}",
        "",
        "RF Probabilities:",
        f"  Disease:  {diagnosis_result.rf_probs['disease']:.4f}",
        f"  Nutrient: {diagnosis_result.rf_probs['nutrient']:.4f}",
        f"  Water:    {diagnosis_result.rf_probs['water']:.4f}",
        "",
        "-" * 50,
        "PRESCRIPTION PLAN",
        "-" * 50,
        "",
    ]

    for item in diagnosis_result.prescriptions:
        rank = item["rank"]
        action = item["action"]
        timeframe = item["timeframe"]
        if rank == 0:
            report_lines.append(f"WARNING: {action}")
        else:
            report_lines.append(f"{rank}. {action}")
            report_lines.append(f"   Timeframe: {timeframe}")
        report_lines.append("")

    report_lines.append("=" * 50)
    report_lines.append("Generated by CropSense")
    report_lines.append("=" * 50)

    report_text = "\n".join(report_lines)

    st.download_button(
        "\U0001f4c4 Export Report",
        data=report_text,
        file_name="cropsense_report.txt",
        mime="text/plain",
    )
