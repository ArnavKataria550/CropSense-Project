# CropSense — Requirements Specification
**Spec ID:** cropsense-mvp  
**Version:** 1.0  
**Status:** Approved  
**Last Updated:** 2025-07-01

---

## Overview

CropSense is a multi-modal crop health diagnostic web application. It accepts a leaf image and environmental inputs (NDVI, temperature, humidity), classifies the stress type (disease / nutrient deficiency / water stress), fuses signals through a Fuzzy Inference System, and outputs a confidence-ranked, human-readable prescription for the farmer. The entire system runs on free, open-source tools and is deployed on Streamlit Community Cloud.

---

## User Stories & Acceptance Criteria

> Format: EARS (Easy Approach to Requirements Syntax)  
> SHALL = mandatory | SHOULD = preferred | MAY = optional

---

### REQ-01 — Leaf Image Upload

**User Story:**  
As a farmer or agronomist, I want to upload a photo of a diseased leaf so that the system can identify what is wrong with my crop.

**Acceptance Criteria:**

- **REQ-01-AC-01:** WHEN the user uploads a leaf image (JPG, JPEG, PNG, WEBP), THEN the system SHALL accept the file and display a preview thumbnail within 2 seconds.
- **REQ-01-AC-02:** WHEN the uploaded file exceeds 10 MB, THEN the system SHALL display an error message: "Image too large. Please upload a file under 10 MB."
- **REQ-01-AC-03:** WHEN a non-image file is uploaded, THEN the system SHALL reject it and show: "Please upload a valid image file (JPG, PNG, WEBP)."
- **REQ-01-AC-04:** WHEN no image is provided and the user clicks Diagnose, THEN the system SHALL display an inline warning: "Leaf image is required to run diagnosis."
- **REQ-01-AC-05:** The system SHALL resize the uploaded image to 224×224 pixels internally before inference, WITHOUT modifying or storing the original file.

---

### REQ-02 — Environmental Input Collection

**User Story:**  
As a farmer, I want to provide my field's location and current weather conditions so that the diagnosis accounts for environmental factors, not just the leaf appearance.

**Acceptance Criteria:**

- **REQ-02-AC-01:** WHEN the user enters a latitude and longitude, THEN the system SHALL fetch the NDVI value for that coordinate from Google Earth Engine using the most recent Sentinel-2 image available within the last 30 days.
- **REQ-02-AC-02:** WHEN the GEE API returns an NDVI value, THEN the system SHALL display it to the user in the format: "NDVI: 0.42 (Moderate vegetation)".
- **REQ-02-AC-03:** WHEN the GEE API fails or times out (>10 seconds), THEN the system SHALL allow the user to manually enter an NDVI value between -1.0 and 1.0.
- **REQ-02-AC-04:** WHEN the user enters GPS coordinates, THEN the system SHOULD auto-fetch temperature (°C) and humidity (%) from the Open-Meteo API for the current date.
- **REQ-02-AC-05:** WHEN Open-Meteo is unavailable, THEN the user SHALL be able to manually enter temperature (0–60°C) and humidity (0–100%) via sliders.
- **REQ-02-AC-06:** WHEN any environmental input is outside its valid range, THEN the system SHALL display a specific validation error before allowing diagnosis to proceed.

---

### REQ-03 — CNN Stress Classification

**User Story:**  
As a system, I need to classify the leaf image into one of three stress categories (disease, nutrient deficiency, water stress) so that downstream components can generate a targeted prescription.

**Acceptance Criteria:**

- **REQ-03-AC-01:** WHEN a preprocessed leaf image is passed to the CNN, THEN the model SHALL return a probability distribution over three classes: `{disease, nutrient, water}` that sums to 1.0.
- **REQ-03-AC-02:** WHEN inference completes, THEN the top class and its probability SHALL be logged internally for audit.
- **REQ-03-AC-03:** The CNN model SHALL be MobileNetV2 fine-tuned on the PlantVillage dataset with the 38 classes remapped to 3 stress categories per the label map in `data/label_map.json`.
- **REQ-03-AC-04:** WHEN the CNN's top-class confidence is below 0.55, THEN the system SHALL flag this as a LOW CONFIDENCE prediction and display a yellow warning banner to the user.
- **REQ-03-AC-05:** CNN inference SHALL complete in under 2 seconds on CPU for a single 224×224 image.

---

### REQ-04 — Environmental Confirmation (Random Forest)

**User Story:**  
As a system, I need to validate and refine the CNN's classification using environmental data so that visually ambiguous cases are diagnosed more accurately.

**Acceptance Criteria:**

- **REQ-04-AC-01:** WHEN CNN output probabilities and environmental inputs (NDVI, temperature, humidity) are available, THEN the Random Forest model SHALL produce a refined probability distribution over the three stress classes.
- **REQ-04-AC-02:** WHEN the Random Forest's top class differs from the CNN's top class, THEN both predictions SHALL be passed into the FIS independently (neither is discarded).
- **REQ-04-AC-03:** The Random Forest SHALL be trained on the synthetic environmental dataset (`data/synthetic_env.csv`, n=2,000) using scikit-learn with `n_estimators=100`.
- **REQ-04-AC-04:** The feature vector fed to the Random Forest SHALL be: `[cnn_disease_prob, cnn_nutrient_prob, cnn_water_prob, ndvi, temperature_normalized, humidity_normalized]`.
- **REQ-04-AC-05:** RF inference SHALL complete in under 0.5 seconds.

---

### REQ-05 — Fuzzy Inference System

**User Story:**  
As a system, I need to combine CNN and RF confidence scores into a single severity estimate per stress type so that uncertainty is quantified before generating a prescription.

**Acceptance Criteria:**

- **REQ-05-AC-01:** WHEN CNN probability, RF probability, and NDVI are available, THEN the FIS SHALL compute a `stress_severity` score in the range [0, 100] for the top stress class using Mamdani inference.
- **REQ-05-AC-02:** The FIS SHALL use triangular (trimf) membership functions for `cnn_confidence` (low/medium/high), `ndvi` (stressed/moderate/healthy), and `rf_confidence` (low/medium/high).
- **REQ-05-AC-03:** The FIS output SHALL be defuzzified using the centroid method.
- **REQ-05-AC-04:** WHEN `stress_severity < 40`, the system SHALL classify severity as LOW. WHEN `40 ≤ stress_severity ≤ 70`, as MODERATE. WHEN `stress_severity > 70`, as CRITICAL.
- **REQ-05-AC-05:** All fuzzy rules SHALL be defined in `fuzzy/fis_engine.py` as a configurable rule list (not hardcoded in-line) to allow future modification.
- **REQ-05-AC-06:** FIS computation SHALL complete in under 1 second.

---

### REQ-06 — Prescription Engine

**User Story:**  
As a farmer, I want to receive a ranked, actionable treatment plan in plain language so that I know exactly what to do to save my crop.

**Acceptance Criteria:**

- **REQ-06-AC-01:** WHEN a stress class and severity band (LOW / MODERATE / CRITICAL) are determined, THEN the Prescription Engine SHALL return an ordered list of 3–5 actions specific to that combination.
- **REQ-06-AC-02:** Each prescription action SHALL include: (a) a priority rank (1 = most urgent), (b) an action statement in plain English, and (c) an estimated timeframe (e.g., "within 24 hours", "within 1 week").
- **REQ-06-AC-03:** Prescription rules SHALL be stored in `prescription/rules.py` as a Python dictionary keyed by `(stress_class, severity_band)` to allow easy extension.
- **REQ-06-AC-04:** WHEN severity is CRITICAL, the first prescription action SHALL always include a contact recommendation (e.g., "Contact your nearest Krishi Vigyan Kendra immediately").
- **REQ-06-AC-05:** WHEN the FIS confidence is LOW (severity < 40), the prescription SHALL be prefixed with: "⚠️ Low confidence diagnosis. Verify with a field agronomist before acting."

---

### REQ-07 — Farmer-Facing Streamlit Interface

**User Story:**  
As a farmer with basic smartphone or computer access, I want a simple, clean interface that walks me through the diagnosis process step by step so that I don't need technical knowledge to use the tool.

**Acceptance Criteria:**

- **REQ-07-AC-01:** The app SHALL have a single-page layout with three clearly labeled sections: (1) Upload Leaf Image, (2) Enter Field Information, (3) View Diagnosis & Prescription.
- **REQ-07-AC-02:** Section 3 SHALL only become visible AFTER a successful diagnosis run.
- **REQ-07-AC-03:** The diagnosis output SHALL display: stress class badge (color-coded), severity band, FIS severity score, a confidence bar chart (using Plotly or Matplotlib), and the ranked prescription list.
- **REQ-07-AC-04:** The app SHALL include an "Export Report" button that downloads a PDF or TXT summary of the diagnosis and prescription.
- **REQ-07-AC-05:** The app SHOULD render correctly on mobile viewport (≥375px width).
- **REQ-07-AC-06:** WHEN the diagnosis is running, THEN a progress spinner SHALL be displayed with status messages: "Analyzing leaf...", "Checking environmental data...", "Running fuzzy analysis...", "Generating prescription...".
- **REQ-07-AC-07:** Page load time on Streamlit Community Cloud SHALL be under 5 seconds (warm), under 10 seconds (cold start).

---

### REQ-08 — CNN Model Training Pipeline

**User Story:**  
As a developer, I need a reproducible training script so that the CNN model can be retrained on updated data without manual intervention.

**Acceptance Criteria:**

- **REQ-08-AC-01:** The training script (`model/train_cnn.py`) SHALL accept command-line arguments for: dataset path, epochs, batch size, learning rate, and output model path.
- **REQ-08-AC-02:** WHEN training completes, THEN the script SHALL save the model in `.h5` format and log: final validation accuracy, macro F1-score, and per-class F1.
- **REQ-08-AC-03:** The training pipeline SHALL include data augmentation: RandomHorizontalFlip, RandomRotation (±20°), RandomBrightness (±20%).
- **REQ-08-AC-04:** Training SHALL use EarlyStopping with patience=5 on validation loss.
- **REQ-08-AC-05:** A `data/label_map.json` file SHALL define the mapping from all 38 PlantVillage classes to the 3 CropSense stress categories.

---

### REQ-09 — System Performance & Reliability

**Acceptance Criteria:**

- **REQ-09-AC-01:** End-to-end inference (image upload → prescription display) SHALL complete in under 8 seconds on Streamlit Community Cloud free tier.
- **REQ-09-AC-02:** The system SHALL handle concurrent single-user sessions without crashing (Streamlit's default session isolation).
- **REQ-09-AC-03:** ALL external API calls (GEE, Open-Meteo) SHALL be wrapped in try/except with user-visible fallback options.
- **REQ-09-AC-04:** The CNN model file SHALL be loaded once at app startup (using `@st.cache_resource`) and NOT reloaded per request.
- **REQ-09-AC-05:** The system SHALL NOT store, log, or transmit user-uploaded images beyond the active session.

---

### REQ-10 — Developer & Deployment Requirements

**Acceptance Criteria:**

- **REQ-10-AC-01:** The project SHALL include a `requirements.txt` with all pinned dependencies.
- **REQ-10-AC-02:** The project SHALL include a `README.md` with: setup instructions, GEE authentication steps, dataset download link, training instructions, and deployment guide.
- **REQ-10-AC-03:** The app SHALL be deployable to Streamlit Community Cloud by connecting the GitHub repository with zero manual server configuration.
- **REQ-10-AC-04:** The `model/cnn_model.h5` file SHALL be stored using Git LFS or downloaded at app startup from a public URL (e.g., GitHub Releases) if it exceeds 100 MB.
- **REQ-10-AC-05:** All source files SHALL include module-level docstrings and inline comments for functions with >10 lines of logic.
