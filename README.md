# CropSense — Multi-Modal Crop Health Diagnosis

CropSense diagnoses crop stress from a leaf image combined with environmental inputs (NDVI, temperature, humidity). It classifies stress type (disease / nutrient deficiency / water stress), estimates severity via a Fuzzy Inference System, and outputs a ranked, plain-language prescription for farmers.

## Project Overview

The pipeline fuses three models:
1. **CNN (MobileNetV2)** — classifies leaf image into 3 stress categories
2. **Random Forest** — refines classification using environmental data
3. **Fuzzy Inference System** — produces a severity score [0–100]

A rule-based prescription engine then maps (stress_class, severity_band) to actionable treatment steps.

## Setup

```bash
# Clone the repository
git clone https://github.com/your-org/cropsense.git
cd cropsense

# Install dependencies
pip install -r requirements.txt

# (Optional) Install Git LFS for model files
git lfs install
git lfs pull
```

## Google Earth Engine Authentication

CropSense uses GEE to fetch NDVI from Sentinel-2 imagery.

### Option A: Browser-based (local development)
```bash
earthengine authenticate
```

### Option B: Service Account (deployment)
1. Create a GEE service account at https://console.cloud.google.com
2. Download the JSON key
3. Set credentials in `.streamlit/secrets.toml`:
```toml
GEE_SERVICE_ACCOUNT = "your-account@project.iam.gserviceaccount.com"
GEE_PRIVATE_KEY = "-----BEGIN RSA PRIVATE KEY-----\n..."
```

## Dataset Download

The CNN is trained on the **PlantVillage dataset**.

- **Source URL:** https://www.kaggle.com/datasets/emmarex/plantdisease
- **Kaggle dataset slug:** `emmarex/plantdisease`
- **Size:** ~700 MB (38 plant disease/healthy classes)

### Download via Kaggle CLI (recommended, e.g. in Google Colab)
```bash
pip install kaggle
# Authenticate: store your Kaggle API token at ~/.kaggle/access_token
kaggle datasets download -d emmarex/plantdisease
unzip -q plantdisease.zip -d ~/datasets/plantvillage/
```

### Or download manually
1. Open https://www.kaggle.com/datasets/emmarex/plantdisease (sign in to Kaggle)
2. Click **Download**, then extract to a directory (e.g., `~/datasets/plantvillage/`)

The 38 original classes are remapped to 3 stress categories via `data/label_map.json`.
The `--data_dir` passed to training must point at the folder that directly
contains the class subfolders (e.g. `Tomato___Early_blight/`, `Potato___Late_blight/`).

## Training

### CNN (run in Google Colab with GPU)
```bash
python model/train_cnn.py \
    --data_dir ~/datasets/plantvillage/ \
    --epochs 30 \
    --batch_size 32 \
    --lr 1e-4 \
    --output model/cnn_model.h5
```

### Random Forest
```bash
# Generate synthetic environmental data
python data/generate_synthetic_env.py

# Train RF
python model/train_rf.py
```

## Running the App

```bash
streamlit run app.py
```

The app will be available at http://localhost:8501

## Deployment (Streamlit Community Cloud)

1. Push your repo to GitHub
2. Go to https://share.streamlit.io
3. Connect your GitHub repository
4. Set secrets in App Settings (copy from `.streamlit/secrets.toml.example`)
5. Deploy — no server configuration needed

## Project Structure

```
cropsense/
├── app.py                  # Streamlit entry point
├── pipeline.py             # Inference orchestrator
├── model/                  # Training scripts and saved models
├── fuzzy/                  # Fuzzy Inference System
├── prescription/           # Prescription rule engine
├── utils/                  # Image, GEE, weather utilities
├── data/                   # Label map and synthetic data
├── tests/                  # Unit and integration tests
├── .streamlit/             # Streamlit config and secrets
└── requirements.txt        # Pinned dependencies
```

## License

This project uses only free and open-source tools.
