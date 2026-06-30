# CropSense — Kiro Steering Rules
> This file guides Kiro's behavior across ALL sessions in this project.
> Kiro will read this before generating any code or making any decisions.

---

## Project Identity

- **Project Name:** CropSense
- **Domain:** Agricultural AI / Precision Farming
- **Target Users:** Farmers and agronomists in India (primary), global (secondary)
- **Constraint:** Every tool used MUST be free and open-source. Never suggest paid APIs, paid cloud services, or proprietary models.

---

## Language & Framework Rules

- **Python version:** 3.10+
- **ML framework:** TensorFlow 2.13 + Keras. Never suggest PyTorch alternatives.
- **Web framework:** Streamlit only. Never suggest Flask, FastAPI, or Gradio.
- **Fuzzy logic:** scikit-fuzzy only. Never suggest a custom FIS implementation from scratch.
- **Satellite data:** Google Earth Engine Python API only. Never suggest Planet, Maxar, or any paid satellite provider.
- **Weather API:** Open-Meteo only. Never suggest OpenWeatherMap, WeatherAPI, or any API requiring a key.

---

## Code Style Rules

- All functions with more than 10 lines MUST have a Google-style docstring with Args and Returns sections.
- All modules MUST have a module-level docstring describing their purpose.
- Type hints are REQUIRED for all function signatures.
- Use `f-strings` for string formatting. Never use `.format()` or `%` formatting.
- Line length: maximum 88 characters (Black formatter standard).
- Import order: stdlib → third-party → local (isort standard).
- All magic numbers MUST be defined as named constants at the top of the file.

---

## Error Handling Rules

- ALL external API calls (GEE, Open-Meteo) MUST be wrapped in try/except.
- External API exceptions MUST be caught at the utils layer and return None — never propagate raw exceptions to app.py.
- The pipeline orchestrator (pipeline.py) MUST catch exceptions per stage and log them with `print(f"[ERROR] Stage N failed: {e}")` before raising to the Streamlit layer.
- Streamlit (app.py) MUST show user-facing errors via `st.error()` only — never show raw Python tracebacks in production.

---

## Testing Rules

- Every new module MUST have a corresponding test file in `tests/`.
- Tests MUST mock all external API calls using `unittest.mock.patch`.
- Test files MUST use the naming convention `test_{module_name}.py`.
- Each test function MUST have a single assertion or a clearly scoped group of related assertions.
- Never write tests that depend on internet connectivity.

---

## Streamlit UI Rules

- Never use `st.experimental_*` deprecated APIs. Use stable equivalents.
- Use `@st.cache_resource` for models, `@st.cache_data` for data loading.
- Session state keys MUST be defined as a constants block at the top of `app.py`.
- Never call model inference directly in app.py — always delegate to `pipeline.py`.
- Display loading state for every operation that takes > 1 second using `st.status()` or `st.spinner()`.

---

## Security Rules

- NEVER hardcode GEE credentials, API keys, or secrets in any Python file.
- Always load secrets via `st.secrets["KEY"]` in Streamlit or `os.environ["KEY"]` in scripts.
- Never log or store user-uploaded images to disk.
- The `.streamlit/secrets.toml` file MUST be in `.gitignore`.

---

## File Naming & Organization Rules

- Model files go in `model/`. Data files go in `data/`. Test files go in `tests/`.
- Never create new top-level directories without updating `design.md §2`.
- Utility functions shared across modules go in `utils/`. Never create module-specific utility files.
- The `prescription/rules.py` file is a data file, not a logic file — it should contain only the `PRESCRIPTIONS` dict and the `get_prescription` function with no business logic beyond a dict lookup.

---

## Kiro Agent Behavior

- When implementing a task, always implement the FULL function, not a stub or placeholder.
- When unsure about a farming/agronomic rule, default to conservative recommendations (err on the side of not recommending harsh chemicals).
- After completing each Phase, run the relevant tests and confirm they pass before marking tasks complete.
- When a task says "per design.md §X.Y", read that section before writing any code.
- When creating a new file, always add the module docstring FIRST before any imports.
