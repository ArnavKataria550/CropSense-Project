# AGENTS.md — CropSense Agent Context

> This file is read by Kiro and any ACP-compatible agent before working in this repository.

## What this project does

CropSense diagnoses crop stress from a leaf image + GPS/environmental inputs. It outputs a ranked, plain-language prescription for farmers. It runs entirely on free tools and deploys to Streamlit Community Cloud.

## Key constraints for all agents

1. **Free tools only.** Never suggest or introduce paid APIs, paid cloud services, proprietary models, or any dependency with a non-free license.
2. **Do not train models during agent sessions.** Model training happens separately in Google Colab. Agents work on inference code, app code, and tests only.
3. **Do not upload or persist user data.** The app is stateless. Never add database connections, file persistence, or logging of user inputs.
4. **Read the spec first.** Before implementing any feature, read `.kiro/specs/cropsense-mvp/requirements.md` and `design.md`. All implementation decisions are documented there.

## How the pipeline works

```
Image → CNN (MobileNetV2) → 3-class stress probs
GPS   → GEE NDVI + Open-Meteo weather
Both  → Random Forest → refined probs
All   → Fuzzy Inference System → severity score
      → Prescription Engine → ranked actions
      → Streamlit UI → farmer sees result
```

## Where to find things

| What | Where |
|------|-------|
| Streamlit app entry | `app.py` |
| Pipeline orchestrator | `pipeline.py` |
| CNN model | `model/cnn_model.h5` (Git LFS) |
| RF model | `model/rf_model.pkl` (Git LFS) |
| FIS definition | `fuzzy/fis_engine.py` |
| Prescription rules | `prescription/rules.py` |
| GEE fetch | `utils/gee_ndvi.py` |
| Weather fetch | `utils/weather.py` |
| Image preprocessing | `utils/image.py` |
| All tests | `tests/` |
| Kiro spec | `.kiro/specs/cropsense-mvp/` |
| Steering rules | `.kiro/steering/project.md` |

## Running the project locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Authenticate GEE (first time only)
earthengine authenticate

# 3. Set up secrets
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit secrets.toml with your GEE service account details

# 4. Run the app
streamlit run app.py

# 5. Run tests
python -m pytest tests/ -v
```

## Current task status

See `.kiro/specs/cropsense-mvp/tasks.md` for the full task list and progress.
