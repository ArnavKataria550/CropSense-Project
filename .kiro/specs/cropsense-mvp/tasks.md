# CropSense — Implementation Task List
**Spec ID:** cropsense-mvp  
**Version:** 1.0  
**Status:** Ready for Implementation  

> **How to use this file with Kiro:**  
> Open the Kiro pane → Specs → cropsense-mvp → select tasks.md  
> Each task maps to requirements in `requirements.md` via REQ-XX tags.  
> Check off tasks as Kiro completes them. Kiro will update this file automatically.

---

## Phase 0 — Project Scaffold

- [x] **TASK-01** · Create project directory structure as defined in `design.md §2`
  - Create all folders: `model/`, `fuzzy/`, `prescription/`, `utils/`, `data/`, `tests/fixtures/`
  - Create empty `__init__.py` in each package folder
  - *Req: REQ-10-AC-01*

- [x] **TASK-02** · Create `requirements.txt` with all pinned dependencies from `design.md §9`
  - *Req: REQ-10-AC-01*

- [x] **TASK-03** · Create `.gitattributes` with Git LFS tracking for `*.h5` and `*.pkl` files
  ```
  *.h5  filter=lfs diff=lfs merge=lfs -text
  *.pkl filter=lfs diff=lfs merge=lfs -text
  ```
  - *Req: REQ-10-AC-04*

- [x] **TASK-04** · Create `README.md` with sections: Project Overview, Setup, GEE Auth, Dataset Download, Training, Deployment
  - *Req: REQ-10-AC-02*

- [x] **TASK-05** · Create `data/label_map.json` with the full 38→3 class mapping from `design.md §3.2`
  - *Req: REQ-08-AC-05*

---

## Phase 1 — Data & Training Pipeline

- [x] **TASK-06** · Create `data/generate_synthetic_env.py` — script to generate `synthetic_env.csv`
  - Use agronomic rules from design.md §3.5 to generate 2,000 rows
  - Columns: `disease_prob, nutrient_prob, water_prob, ndvi, temp, humidity, true_class`
  - Add Gaussian noise (σ=0.05) to all float columns for realism
  - Save to `data/synthetic_env.csv`
  - *Req: REQ-04-AC-03*

- [x] **TASK-07** · Create `model/train_cnn.py` — MobileNetV2 fine-tuning script
  - Accept CLI args: `--data_dir`, `--epochs` (default 30), `--batch_size` (default 32), `--lr` (default 1e-4), `--output` (default `model/cnn_model.h5`)
  - Load PlantVillage images, remap labels using `data/label_map.json`
  - Apply augmentations: RandomHorizontalFlip, RandomRotation(0.2), RandomBrightness(0.2)
  - Build MobileNetV2 model (freeze first 100 layers, add custom head per `design.md §3.2`)
  - Train with EarlyStopping(patience=5), ModelCheckpoint(save_best_only=True)
  - Log final val_accuracy, macro F1, per-class F1 to stdout
  - Save model to `.h5`
  - *Req: REQ-08-AC-01, REQ-08-AC-02, REQ-08-AC-03, REQ-08-AC-04, REQ-03-AC-03*

- [x] **TASK-08** · Create `model/train_rf.py` — Random Forest training script
  - Load `data/synthetic_env.csv`
  - Build feature matrix per `design.md §3.5`
  - Train `RandomForestClassifier(n_estimators=100, random_state=42)`
  - Evaluate with 5-fold cross-validation, print accuracy
  - Save model with `joblib.dump` to `model/rf_model.pkl`
  - *Req: REQ-04-AC-03*

---

## Phase 2 — Utility Modules

- [x] **TASK-09** · Create `utils/image.py` — image preprocessor
  - Implement `preprocess_image(image_bytes: bytes) -> np.ndarray`
  - Decode bytes → OpenCV BGR → RGB → resize 224×224 (INTER_AREA) → normalize → expand_dims
  - Add module docstring + inline comments
  - *Req: REQ-01-AC-05, REQ-03-AC-05*

- [x] **TASK-10** · Create `utils/gee_ndvi.py` — GEE NDVI fetcher
  - Implement `get_ndvi(lat, lon, days_back=30) -> float | None`
  - Use Sentinel-2 SR Harmonized collection with cloud filter <20%
  - Compute NDVI = (B8 - B4) / (B8 + B4)
  - Wrap entire function in try/except, return None on any failure
  - Add 10-second timeout via threading.Timer pattern
  - *Req: REQ-02-AC-01, REQ-02-AC-03, REQ-09-AC-03*

- [x] **TASK-11** · Create `utils/weather.py` — Open-Meteo weather fetcher
  - Implement `get_weather(lat, lon) -> dict | None`
  - Call Open-Meteo `current` endpoint for `temperature_2m, relative_humidity_2m`
  - Set `requests.get` timeout=8 seconds
  - Return `{"temperature_2m": float, "relative_humidity_2m": float}` or None
  - *Req: REQ-02-AC-04, REQ-02-AC-05, REQ-09-AC-03*

---

## Phase 3 — Model Inference Wrappers

- [x] **TASK-12** · Create `model/cnn_classifier.py` — CNN inference wrapper
  - Implement `predict_stress(image_tensor: np.ndarray, model) -> dict`
  - Call `model.predict(image_tensor)[0]`
  - Return `{"disease": float, "nutrient": float, "water": float}`
  - Add assertion that values sum to ~1.0 (within 1e-5 tolerance)
  - *Req: REQ-03-AC-01, REQ-03-AC-02*

- [x] **TASK-13** · Create `model/rf_confirmer.py` — RF inference wrapper
  - Implement `confirm_stress(cnn_probs, ndvi, temp, humidity, rf_model) -> dict`
  - Build 6-feature vector per `design.md §3.5`
  - Call `rf_model.predict_proba([[features]])[0]`
  - Return class-keyed probability dict
  - *Req: REQ-04-AC-01, REQ-04-AC-04*

---

## Phase 4 — Fuzzy Inference System

- [x] **TASK-14** · Create `fuzzy/fis_engine.py` — Mamdani FIS
  - Define all 3 input universe variables and output variable per `design.md §3.6`
  - Define all 8 fuzzy rules using `ctrl.Rule`
  - Implement `compute_severity(cnn_top_prob, rf_top_prob, ndvi) -> float`
  - Use `ctrl.ControlSystemSimulation`, set inputs, call `.compute()`, return `output['stress_severity']`
  - Return severity as float in [0, 100]
  - Add `get_severity_band(severity: float) -> str` returning "LOW" | "MODERATE" | "CRITICAL"
  - *Req: REQ-05-AC-01 through REQ-05-AC-06*

---

## Phase 5 — Prescription Engine

- [x] **TASK-15** · Create `prescription/rules.py` — prescription rule dictionary
  - Define `PRESCRIPTIONS: dict[tuple[str, str], list[dict]]`
  - Implement all 9 combinations: 3 stress classes × 3 severity bands
  - Each entry: list of 3–5 dicts with keys: `rank`, `action`, `timeframe`
  - CRITICAL entries MUST include KVK contact action (REQ-06-AC-04)
  - Implement `get_prescription(stress_class, severity_band, low_confidence) -> list[dict]`
  - If `low_confidence=True`, prepend warning item to returned list (REQ-06-AC-05)
  - *Req: REQ-06-AC-01 through REQ-06-AC-05*

---

## Phase 6 — Pipeline Orchestrator

- [x] **TASK-16** · Create `pipeline.py` — main inference orchestrator
  - Define `DiagnosisResult` dataclass per `design.md §3.8`
  - Implement `run_pipeline(image_bytes, lat, lon, ndvi_override, temp_override, humidity_override) -> DiagnosisResult`
  - Stage sequence:
    1. Call `preprocess_image(image_bytes)`
    2. Call `predict_stress(tensor, cnn_model)` → `cnn_probs`
    3. Call `get_ndvi(lat, lon)` or use override
    4. Call `get_weather(lat, lon)` or use overrides
    5. Call `confirm_stress(cnn_probs, ndvi, temp, humidity, rf_model)` → `rf_probs`
    6. Get top class from cnn_probs
    7. Call `compute_severity(cnn_top_prob, rf_top_prob, ndvi)` → `severity_score`
    8. Call `get_severity_band(severity_score)` → `severity_band`
    9. Set `low_confidence = cnn_top_prob < 0.55`
    10. Call `get_prescription(stress_class, severity_band, low_confidence)` → `prescriptions`
    11. Return `DiagnosisResult(...)`
  - Wrap each stage in try/except with specific error types
  - *Req: REQ-03 through REQ-06, REQ-09-AC-01, REQ-09-AC-03*

---

## Phase 7 — Streamlit Application

- [x] **TASK-17** · Create `app.py` — Streamlit UI skeleton
  - Set page config: title="CropSense", page_icon="🌿", layout="wide"
  - Load models with `@st.cache_resource` calling `load_models()` from `pipeline.py`
  - Initialize session state keys: `diagnosis_result`, `ndvi_fetched`, `weather_fetched`, `image_bytes`
  - Create three layout sections using `st.container()` and `st.divider()`
  - *Req: REQ-07-AC-01, REQ-09-AC-04*

- [x] **TASK-18** · Implement Section 1 — Leaf Image Upload in `app.py`
  - Use `st.file_uploader("Upload a leaf photo", type=["jpg","jpeg","png","webp"])`
  - Validate file size: if `len(file.read()) > 10_000_000` → `st.error(...)`
  - Display thumbnail: `st.image(file, caption="Uploaded leaf", width=250)`
  - Store bytes in `st.session_state.image_bytes`
  - *Req: REQ-01-AC-01 through REQ-01-AC-04*

- [x] **TASK-19** · Implement Section 2 — Field Information in `app.py`
  - Lat/lon inputs with `st.number_input` (defaults: 20.5937, 78.9629 for India center)
  - "Fetch Environmental Data" button → call `get_ndvi` and `get_weather`, store in session state
  - Show NDVI result with `st.metric("NDVI", value, ndvi_label)` where label = "Stressed/Moderate/Healthy"
  - If fetch fails, show manual sliders for NDVI (-1.0 to 1.0, step=0.01), temp (0-60, step=0.5), humidity (0-100, step=1)
  - "🔍 Run Diagnosis" button with `st.button`, disabled if no image uploaded
  - *Req: REQ-02-AC-01 through REQ-02-AC-06*

- [x] **TASK-20** · Implement diagnosis execution in `app.py`
  - On button click, show progress with `st.status()` context manager
  - Four status steps: "Analyzing leaf image...", "Fetching satellite data...", "Running fuzzy analysis...", "Generating prescription..."
  - Call `run_pipeline(...)` inside status block
  - Store result in `st.session_state.diagnosis_result`
  - On exception, show `st.error("Diagnosis failed. Please try again.")`
  - *Req: REQ-07-AC-06*

- [x] **TASK-21** · Implement Section 3 — Results Display in `app.py`
  - Only render if `st.session_state.diagnosis_result is not None`
  - Show stress class badge using `st.success/warning/error` based on class
  - Show severity band with colored `st.metric`
  - Show low-confidence warning if `result.low_confidence` using `st.warning`
  - Create Plotly grouped bar chart: CNN probs vs RF probs per stress class
  - Display prescription as numbered list with `st.markdown` styled items
  - *Req: REQ-07-AC-02, REQ-07-AC-03*

- [x] **TASK-22** · Implement Export Report button in `app.py`
  - Generate a plain-text report string from `DiagnosisResult`
  - Use `st.download_button("📄 Export Report", data=report_text, file_name="cropsense_report.txt", mime="text/plain")`
  - *Req: REQ-07-AC-04*

- [x] **TASK-23** · Add mobile responsiveness CSS to `app.py`
  - Inject `st.markdown("<style>...</style>", unsafe_allow_html=True)` with responsive column rules
  - Test with browser DevTools at 375px viewport
  - *Req: REQ-07-AC-05*

---

## Phase 8 — Tests

- [x] **TASK-24** · Create `tests/test_pipeline.py` — end-to-end pipeline test
  - Test: `run_pipeline` with `tests/fixtures/sample_leaf.jpg` and mock env inputs returns a `DiagnosisResult`
  - Test: result stress_class is one of {"disease", "nutrient", "water"}
  - Test: result severity_band is one of {"LOW", "MODERATE", "CRITICAL"}
  - Test: len(result.prescriptions) >= 3
  - Use `unittest.mock.patch` to mock GEE and weather calls
  - *Req: REQ-09-AC-01*

- [x] **TASK-25** · Create `tests/test_fis.py` — FIS unit tests
  - Test: high cnn_conf (0.9) + high rf_conf (0.9) + low ndvi (0.1) → severity > 70 (CRITICAL)
  - Test: low cnn_conf (0.3) → severity < 40 (LOW)
  - Test: output is always in [0, 100]
  - Test: `get_severity_band` returns correct string for 25, 55, 85
  - *Req: REQ-05-AC-01, REQ-05-AC-04*

- [x] **TASK-26** · Create `tests/test_prescription.py` — prescription completeness tests
  - Test: All 9 (class, band) combinations return a non-empty list
  - Test: All CRITICAL prescriptions include a KVK contact action
  - Test: `low_confidence=True` prepends a warning item
  - Test: All action dicts have keys: rank, action, timeframe
  - *Req: REQ-06-AC-01 through REQ-06-AC-05*

- [x] **TASK-27** · Add `tests/fixtures/sample_leaf.jpg`
  - Download one royalty-free leaf image for use as test fixture
  - Verify it passes `preprocess_image` without errors

---

## Phase 9 — Deployment & Documentation

- [x] **TASK-28** · Create `.streamlit/config.toml`
  ```toml
  [server]
  maxUploadSize = 10
  
  [theme]
  primaryColor = "#2E7D32"
  backgroundColor = "#FAFAFA"
  secondaryBackgroundColor = "#F0F4F0"
  textColor = "#1A1A1A"
  ```

- [x] **TASK-29** · Create `.streamlit/secrets.toml.example` (template for GEE auth)
  ```toml
  GEE_SERVICE_ACCOUNT = "your-service-account@project.iam.gserviceaccount.com"
  GEE_PRIVATE_KEY = "paste-your-private-key-here"
  ```

- [ ] **TASK-30** · Deploy to Streamlit Community Cloud
  - Connect GitHub repo at share.streamlit.io
  - Set secrets from `secrets.toml.example`
  - Verify cold start < 10s and warm response < 5s
  - Test on mobile browser at 375px
  - *Req: REQ-07-AC-07, REQ-10-AC-03*

---

## Task Dependency Graph

```
TASK-01 → TASK-02, TASK-03, TASK-04, TASK-05
TASK-05 → TASK-07
TASK-06 → TASK-08
TASK-07, TASK-08 → [requires manual Colab training run → produces .h5 and .pkl]
TASK-09 → TASK-12 → TASK-16
TASK-10 → TASK-16
TASK-11 → TASK-16
TASK-13 → TASK-16
TASK-14 → TASK-16
TASK-15 → TASK-16
TASK-16 → TASK-17 → TASK-18 → TASK-19 → TASK-20 → TASK-21 → TASK-22 → TASK-23
TASK-16 → TASK-24 → TASK-27
TASK-14 → TASK-25
TASK-15 → TASK-26
TASK-23 → TASK-28 → TASK-29 → TASK-30
```

---

## Progress Summary

| Phase | Tasks | Status |
|-------|-------|--------|
| Phase 0 — Scaffold | TASK-01 to 05 | ✅ Complete |
| Phase 1 — Training Pipeline | TASK-06 to 08 | ✅ Complete |
| Phase 2 — Utility Modules | TASK-09 to 11 | ✅ Complete |
| Phase 3 — Model Wrappers | TASK-12 to 13 | ✅ Complete |
| Phase 4 — Fuzzy System | TASK-14 | ✅ Complete |
| Phase 5 — Prescription | TASK-15 | ✅ Complete |
| Phase 6 — Pipeline | TASK-16 | ✅ Complete |
| Phase 7 — Streamlit App | TASK-17 to 23 | ✅ Complete |
| Phase 8 — Tests | TASK-24 to 27 | ✅ Complete (49 tests passing) |
| Phase 9 — Deployment | TASK-28 to 29 | ✅ Complete |
| Phase 9 — Deployment | TASK-30 | ⬜ Manual step (Streamlit Cloud) |
| **Total** | **30 tasks** | **29 / 30 complete** |
