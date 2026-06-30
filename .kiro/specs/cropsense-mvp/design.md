# CropSense — Technical Design Document
**Spec ID:** cropsense-mvp  
**Version:** 1.0  
**Status:** Approved  

---

## 1. Architecture Overview

CropSense follows a **sequential multi-stage inference pipeline** with three distinct model components and a rule engine, all orchestrated by a Streamlit web application.

```
┌─────────────────────────────────────────────────────────────────────┐
│                        STREAMLIT APP (app.py)                       │
│                                                                     │
│  ┌──────────┐   ┌──────────────┐   ┌───────────────────────────┐   │
│  │  UI Layer │   │ Pipeline     │   │ Output Layer              │   │
│  │           │   │ Orchestrator │   │                           │   │
│  │ - Upload  │──▶│              │──▶│ - Confidence bar chart    │   │
│  │ - GPS/Env │   │ run_pipeline │   │ - Stress class badge      │   │
│  │ - Sliders │   │ (pipeline.py)│   │ - Severity band           │   │
│  └──────────┘   └──────┬───────┘   │ - Prescription list       │   │
│                         │           │ - Export button           │   │
└─────────────────────────┼───────────┴───────────────────────────┘   
                          │                                            
          ┌───────────────▼───────────────────────────────┐           
          │              INFERENCE PIPELINE               │           
          │                                               │           
          │  [1] ImagePreprocessor (utils/image.py)       │           
          │        │ resize → normalize → tensor          │           
          │        ▼                                      │           
          │  [2] CNNClassifier (model/cnn_model.h5)       │           
          │        │ MobileNetV2 → [p_disease, p_nut, p_water] │      
          │        ▼                                      │           
          │  [3] EnvInputProcessor (utils/weather.py,     │           
          │       utils/gee_ndvi.py)                      │           
          │        │ → [ndvi, temp_norm, humid_norm]      │           
          │        ▼                                      │           
          │  [4] RandomForestConfirmer (model/rf_model.pkl)│          
          │        │ → [rf_disease, rf_nut, rf_water]     │           
          │        ▼                                      │           
          │  [5] FuzzyInferenceSystem (fuzzy/fis_engine.py)│          
          │        │ → stress_severity [0-100]            │           
          │        ▼                                      │           
          │  [6] PrescriptionEngine (prescription/rules.py)│          
          │        → ranked_actions[]                     │           
          └───────────────────────────────────────────────┘           
```

---

## 2. Project File Structure

```
cropsense/
├── app.py                          # Streamlit entry point
├── pipeline.py                     # Orchestrates all 6 inference stages
│
├── model/
│   ├── train_cnn.py                # MobileNetV2 fine-tuning script (Google Colab)
│   ├── cnn_model.h5                # Saved Keras model (Git LFS)
│   ├── rf_model.pkl                # Saved Random Forest (joblib)
│   └── train_rf.py                 # RF training script on synthetic data
│
├── fuzzy/
│   └── fis_engine.py               # scikit-fuzzy Mamdani FIS definition
│
├── prescription/
│   └── rules.py                    # (stress_class, severity_band) → actions[]
│
├── utils/
│   ├── image.py                    # OpenCV preprocessing
│   ├── gee_ndvi.py                 # Google Earth Engine NDVI fetch
│   └── weather.py                  # Open-Meteo temperature/humidity fetch
│
├── data/
│   ├── label_map.json              # PlantVillage 38-class → 3-class remapping
│   └── synthetic_env.csv           # 2,000-row synthetic environmental dataset
│
├── tests/
│   ├── test_pipeline.py            # End-to-end pipeline tests
│   ├── test_fis.py                 # FIS output range and rule tests
│   ├── test_prescription.py        # Prescription completeness tests
│   └── fixtures/
│       └── sample_leaf.jpg         # Test fixture image
│
├── .kiro/
│   ├── specs/cropsense-mvp/
│   │   ├── requirements.md         # This document's sibling
│   │   ├── design.md               # This document
│   │   └── tasks.md                # Implementation task list
│   ├── hooks/
│   │   ├── test-on-save.json       # Auto-run tests on .py save
│   │   └── lint-on-save.json       # Auto-lint on save
│   └── steering/
│       └── project.md              # Kiro steering rules
│
├── requirements.txt
├── .gitattributes                  # Git LFS config for .h5 files
└── README.md
```

---

## 3. Component Specifications

### 3.1 ImagePreprocessor (`utils/image.py`)

```python
# Interface
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Input:  Raw image bytes from Streamlit file_uploader
    Output: float32 numpy array of shape (1, 224, 224, 3), values in [0.0, 1.0]
    """
```

**Implementation:**
- Decode bytes → OpenCV BGR image
- Resize to 224×224 using `cv2.INTER_AREA` (better for downscaling)
- Convert BGR → RGB
- Normalize to [0, 1] by dividing by 255.0
- Add batch dimension: `np.expand_dims(img, axis=0)`

---

### 3.2 CNNClassifier (loaded in `pipeline.py`)

```python
# Interface
def predict_stress(image_tensor: np.ndarray) -> dict:
    """
    Input:  Preprocessed image tensor (1, 224, 224, 3)
    Output: {"disease": float, "nutrient": float, "water": float}
            Values sum to 1.0
    """
```

**Model Architecture:**
```
MobileNetV2 (ImageNet weights, include_top=False)
  → GlobalAveragePooling2D
  → Dense(128, activation='relu')
  → Dropout(0.3)
  → Dense(3, activation='softmax')
```

**Training Config:**
- Freeze first 100 MobileNetV2 layers
- Optimizer: Adam(lr=1e-4)
- Loss: categorical_crossentropy
- Callbacks: EarlyStopping(patience=5, monitor='val_loss'), ModelCheckpoint

**Label Map** (`data/label_map.json`):
```json
{
  "disease": [
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus", "Potato___Early_blight", "Potato___Late_blight",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Corn___Common_rust",
    "Corn___Northern_Leaf_Blight", "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Apple___Apple_scab",
    "Apple___Black_rot", "Apple___Cedar_apple_rust"
  ],
  "nutrient": [
    "Citrus___Haunglongbing_(Citrus_greening)", "Tomato___Yellow_Leaf_Curl_Virus",
    "Strawberry___Leaf_scorch", "Peach___Bacterial_spot",
    "Pepper,_bell___Bacterial_spot", "Squash___Powdery_mildew",
    "Raspberry___healthy", "Soybean___healthy"
  ],
  "water": [
    "Tomato___healthy", "Potato___healthy", "Corn___healthy",
    "Grape___healthy", "Apple___healthy", "Cherry_(including_sour)___healthy",
    "Peach___healthy", "Pepper,_bell___healthy", "Strawberry___healthy",
    "Blueberry___healthy", "Orange___Haunglongbing_(Citrus_greening)"
  ]
}
```

---

### 3.3 GEE NDVI Fetcher (`utils/gee_ndvi.py`)

```python
# Interface
def get_ndvi(lat: float, lon: float, days_back: int = 30) -> float | None:
    """
    Input:  GPS coordinates, lookback window in days
    Output: NDVI float in [-1.0, 1.0], or None on failure
    """
```

**Implementation:**
```python
import ee
ee.Initialize(project='your-project-id')   # uses GEE service account or browser auth

def get_ndvi(lat, lon, days_back=30):
    point = ee.Geometry.Point([lon, lat])
    end = ee.Date(datetime.utcnow().isoformat())
    start = end.advance(-days_back, 'day')
    s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(point)
            .filterDate(start, end)
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
            .sort('system:time_start', False)
            .first())
    ndvi_img = s2.normalizedDifference(['B8', 'B4'])
    result = ndvi_img.reduceRegion(ee.Reducer.mean(), point, 10).get('nd')
    return result.getInfo()   # Returns float or None
```

---

### 3.4 Weather Fetcher (`utils/weather.py`)

```python
# Interface
def get_weather(lat: float, lon: float) -> dict | None:
    """
    Output: {"temperature_2m": float (°C), "relative_humidity_2m": float (%)}
            or None on failure
    """
```

**API Call:**
```
GET https://api.open-meteo.com/v1/forecast
  ?latitude={lat}&longitude={lon}
  &current=temperature_2m,relative_humidity_2m
  &timezone=auto
```
No API key required.

---

### 3.5 RandomForestConfirmer (`model/rf_model.pkl`)

```python
# Interface
def confirm_stress(cnn_probs: dict, ndvi: float, temp: float, humidity: float) -> dict:
    """
    Input:  CNN probabilities + environmental scalars
    Output: {"disease": float, "nutrient": float, "water": float}
    """
```

**Feature vector construction:**
```python
features = [
    cnn_probs["disease"],
    cnn_probs["nutrient"],
    cnn_probs["water"],
    ndvi,                           # raw, range [-1, 1]
    (temp - 0) / 60,               # min-max normalize [0°C, 60°C]
    humidity / 100                  # normalize [0%, 100%]
]
```

**Training Data Schema** (`data/synthetic_env.csv`):
```
columns: disease_prob, nutrient_prob, water_prob, ndvi, temp, humidity, true_class
rows:    2000 synthetic samples generated from agronomic rules
```

---

### 3.6 FuzzyInferenceSystem (`fuzzy/fis_engine.py`)

**Universe Variables:**

| Variable | Range | Membership Functions |
|----------|-------|---------------------|
| `cnn_confidence` | [0.0, 1.0] | low: trimf(0, 0, 0.5), medium: trimf(0.3, 0.5, 0.7), high: trimf(0.5, 1.0, 1.0) |
| `rf_confidence` | [0.0, 1.0] | low: trimf(0, 0, 0.5), medium: trimf(0.3, 0.5, 0.7), high: trimf(0.5, 1.0, 1.0) |
| `ndvi` | [-1.0, 1.0] | stressed: trapmf(-1,-1,0.1,0.3), moderate: trimf(0.2,0.4,0.6), healthy: trapmf(0.5,0.7,1,1) |
| `stress_severity` (output) | [0, 100] | low: trimf(0,0,40), moderate: trimf(30,50,70), critical: trimf(60,100,100) |

**Fuzzy Rules:**
```
R1: IF cnn_confidence IS high AND rf_confidence IS high AND ndvi IS stressed
    THEN stress_severity IS critical

R2: IF cnn_confidence IS high AND rf_confidence IS high AND ndvi IS moderate
    THEN stress_severity IS moderate

R3: IF cnn_confidence IS high AND rf_confidence IS medium
    THEN stress_severity IS moderate

R4: IF cnn_confidence IS medium AND rf_confidence IS medium
    THEN stress_severity IS moderate

R5: IF cnn_confidence IS low OR rf_confidence IS low
    THEN stress_severity IS low

R6: IF cnn_confidence IS high AND ndvi IS healthy
    THEN stress_severity IS low    # Possible misclassification

R7: IF cnn_confidence IS medium AND ndvi IS stressed
    THEN stress_severity IS moderate

R8: IF cnn_confidence IS high AND rf_confidence IS high AND ndvi IS healthy
    THEN stress_severity IS low
```

**Defuzzification:** Centroid method via `fuzz.defuzz(x_severity, aggregated, 'centroid')`

---

### 3.7 PrescriptionEngine (`prescription/rules.py`)

**Data Structure:**
```python
PRESCRIPTIONS: dict[tuple[str, str], list[dict]] = {
    ("disease", "CRITICAL"): [
        {"rank": 1, "action": "Apply copper-based fungicide (e.g., Blitox 50 WP, 3g/L water) to all leaves including undersides.", "timeframe": "Within 24 hours"},
        {"rank": 2, "action": "Remove and destroy all visibly infected leaves. Do NOT compost them.", "timeframe": "Within 24 hours"},
        {"rank": 3, "action": "Improve air circulation by pruning dense canopy. Space plants to reduce humidity.", "timeframe": "Within 3 days"},
        {"rank": 4, "action": "Avoid overhead irrigation. Switch to drip irrigation to keep foliage dry.", "timeframe": "Within 1 week"},
        {"rank": 5, "action": "Contact your nearest Krishi Vigyan Kendra (KVK) for field-level diagnosis.", "timeframe": "Immediately"},
    ],
    ("disease", "MODERATE"): [...],
    ("disease", "LOW"): [...],
    ("nutrient", "CRITICAL"): [
        {"rank": 1, "action": "Apply NPK 19-19-19 water-soluble fertilizer at 5g/L as foliar spray.", "timeframe": "Within 24 hours"},
        {"rank": 2, "action": "Test soil pH. Adjust to 6.0–6.8 using lime (if acidic) or sulfur (if alkaline).", "timeframe": "Within 3 days"},
        {"rank": 3, "action": "Apply micronutrient mix (zinc sulfate 0.5%) as foliar spray if yellowing is interveinal.", "timeframe": "Within 3 days"},
        {"rank": 4, "action": "Ensure organic matter (compost/FYM) at 5 tonnes/hectare for nutrient retention.", "timeframe": "Within 1 week"},
        {"rank": 5, "action": "Contact your nearest Krishi Vigyan Kendra (KVK) for soil testing.", "timeframe": "Immediately"},
    ],
    # ... all 9 combinations (3 classes × 3 severity bands)
}
```

---

### 3.8 Pipeline Orchestrator (`pipeline.py`)

```python
# Interface
@dataclass
class DiagnosisResult:
    stress_class: str           # "disease" | "nutrient" | "water"
    cnn_probs: dict             # {disease: float, nutrient: float, water: float}
    rf_probs: dict              # same shape
    ndvi: float
    severity_score: float       # FIS output [0, 100]
    severity_band: str          # "LOW" | "MODERATE" | "CRITICAL"
    low_confidence: bool        # True if cnn top prob < 0.55
    prescriptions: list[dict]   # Ranked action list

def run_pipeline(
    image_bytes: bytes,
    lat: float,
    lon: float,
    ndvi_override: float | None = None,
    temp_override: float | None = None,
    humidity_override: float | None = None
) -> DiagnosisResult:
    ...
```

---

## 4. Sequence Diagram

```
Farmer          Streamlit App       pipeline.py     GEE API     Open-Meteo
  │                  │                   │              │             │
  │── Upload image ──▶                   │              │             │
  │── Enter GPS ─────▶                   │              │             │
  │── Click Diagnose ▶                   │              │             │
  │                  │── run_pipeline ──▶│              │             │
  │                  │                   │── get_ndvi ─▶│             │
  │                  │                   │◀─ ndvi float ─│             │
  │                  │                   │── get_weather ────────────▶│
  │                  │                   │◀─ {temp, humidity} ────────│
  │                  │                   │                             │
  │                  │   [preprocess image]                            │
  │                  │   [CNN inference → cnn_probs]                   │
  │                  │   [RF inference → rf_probs]                     │
  │                  │   [FIS computation → severity_score]            │
  │                  │   [Prescription lookup → actions[]]             │
  │                  │◀─ DiagnosisResult ─│                            │
  │◀─ Display output ─│                   │                            │
```

---

## 5. Streamlit App Layout

```
┌────────────────────────────────────────────────────────┐
│  🌿 CropSense — Crop Health Diagnosis                  │
│  [tagline: Multi-stress AI diagnosis for your field]   │
├────────────────────────────────────────────────────────┤
│  SECTION 1: Upload Leaf Image                          │
│  ┌─────────────────┐  ┌────────────────────────────┐  │
│  │ [file_uploader] │  │  [thumbnail preview]        │  │
│  └─────────────────┘  └────────────────────────────┘  │
├────────────────────────────────────────────────────────┤
│  SECTION 2: Field Information                          │
│  Latitude [____]   Longitude [____]  [Fetch Auto ▶]   │
│                                                        │
│  NDVI: [auto-filled or manual slider -1.0 to 1.0]     │
│  Temperature: [auto-filled or slider 0–60°C]          │
│  Humidity:    [auto-filled or slider 0–100%]          │
│                                                        │
│  [  🔍 Run Diagnosis  ]                               │
├────────────────────────────────────────────────────────┤
│  SECTION 3: Diagnosis Results  (visible after run)     │
│  ┌───────────────────────┐ ┌──────────────────────┐   │
│  │ Stress Class: DISEASE  │ │ Severity: CRITICAL   │   │
│  │ [colored badge]        │ │ FIS Score: 82.3/100  │   │
│  └───────────────────────┘ └──────────────────────┘   │
│  [Plotly bar chart: CNN vs RF confidence per class]    │
│                                                        │
│  📋 Prescription Plan                                  │
│  1. [Action 1] — within 24 hours                      │
│  2. [Action 2] — within 3 days                        │
│  ...                                                   │
│                                                        │
│  [📄 Export Report]                                    │
└────────────────────────────────────────────────────────┘
```

---

## 6. Data Flow & State Management

Streamlit uses session state to persist results across reruns:

```python
# app.py session state keys
st.session_state.diagnosis_result   # DiagnosisResult | None
st.session_state.ndvi_fetched       # float | None
st.session_state.weather_fetched    # dict | None
st.session_state.image_bytes        # bytes | None
```

---

## 7. Model Loading Strategy

Both models are loaded once using `@st.cache_resource` to avoid per-request overhead:

```python
@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model("model/cnn_model.h5")
    rf = joblib.load("model/rf_model.pkl")
    return cnn, rf
```

---

## 8. Error Handling Matrix

| Failure Point | Detection | User-Visible Response |
|---|---|---|
| Invalid image format | File extension check | Error banner + re-upload prompt |
| Image too large (>10MB) | `len(bytes) > 10e6` | Error banner |
| GEE timeout / auth failure | `try/except ee.EEException` | Manual NDVI slider shown |
| Open-Meteo unavailable | `requests.exceptions.Timeout` | Manual temp/humidity sliders |
| CNN low confidence (<0.55) | `max(cnn_probs) < 0.55` | Yellow warning banner |
| Pipeline exception | `try/except Exception` | Red error with traceback (dev mode) or generic message (prod) |

---

## 9. Dependencies

```
# requirements.txt (pinned)
tensorflow==2.13.0
scikit-learn==1.3.2
scikit-fuzzy==0.4.2
earthengine-api==0.1.370
streamlit==1.28.0
opencv-python-headless==4.8.1.78
numpy==1.24.4
pandas==2.1.1
plotly==5.17.0
joblib==1.3.2
requests==2.31.0
albumentations==1.3.1
```

---

## 10. Deployment Architecture

```
GitHub Repository (main branch)
    │
    ▼ (auto-deploy on push)
Streamlit Community Cloud (free tier)
    │
    ├── Reads: model/cnn_model.h5 (from Git LFS or startup download)
    ├── Reads: model/rf_model.pkl
    ├── Calls: GEE API (authenticated via st.secrets["GEE_SERVICE_ACCOUNT"])
    └── Calls: Open-Meteo API (no auth needed)
```

**Secrets management** (Streamlit Community Cloud → App Settings → Secrets):
```toml
# .streamlit/secrets.toml (local dev only, NOT committed)
GEE_SERVICE_ACCOUNT = "cropsense@your-project.iam.gserviceaccount.com"
GEE_PRIVATE_KEY = "-----BEGIN RSA PRIVATE KEY-----\n..."
```
