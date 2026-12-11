# Karachi 24-Hour Weather & Air Quality Forecasting System

End-to-end serverless forecasting pipeline for **Karachi, Pakistan** (`24.8607 N, 67.0011 E`), predicting six meteorological and air-quality metrics 24 hours ahead using a multi-source feature pipeline, Hopsworks Feature Store & Model Registry, multi-family ML models, a 4-node LangGraph reasoning layer, and a Streamlit dashboard.

## Forecasted Metrics

1. **Air Quality Index (US-EPA 0–500 Standard)** — OpenWeather pollutant concentrations (`PM2.5`, `PM10`, `NO2`, `SO2`, `O3`, `CO`) are converted via US EPA piecewise-linear breakpoints and fused with AQICN station readings and Open-Meteo air-quality feeds.
2. **Temperature (°C)**
3. **Precipitation (`mm/h` and Rain Probability `%`)**
4. **Relative Humidity (`%`)**
5. **UV Index**
6. **Wind (`km/h` speed and `0–360°` bearing via circular sin/cos modeling)**

## Architecture

- **Feature Pipeline (`src/karachi_forecast/data/`)**: Hourly multi-source ingestion, circular wind & weighted AQI fusion, 3-tier missingness imputation (linear interpolation <= 3h, 14-day diurnal median 4–24h, Karachi monthly climatology > 24h), cyclical/lag/ROC/rolling features, and 24h-shifted targets.
- **Feature Store & Model Registry (`src/karachi_forecast/store/`)**: Hopsworks Feature Store + Model Registry (`hopsworks_store.py`) paired with a local Parquet/JSON mirror (`local_store.py`) for CI and offline validation.
- **Training Pipeline (`src/karachi_forecast/modeling/`)**: Chronological split with 24h purge gap; trains **SARIMAX**, **Ridge**, **Random Forest**, and **PyTorch LSTM** against a **24h persistence baseline**, evaluated on RMSE, MAE, and R² with champion-challenger promotion gating.
- **Agentic Layer (`src/karachi_forecast/agents/`)**: 4-node LangGraph `StateGraph` (**Forecast Agent -> Alert Agent -> Weather Report Agent -> Drift Agent**) backed by Groq (`llama-3.3-70b-versatile`) with deterministic template fallbacks, Forecast Ledger state persistence, LLM call/failure logging, and PSI/KS data drift + rolling RMSE model drift monitoring.
- **Analytics & Dashboard (`src/karachi_forecast/analytics/`, `app.py`)**: Historical EDA, global/local **SHAP** and **LIME** attributions, and a Streamlit Community Cloud dashboard.
- **CI/CD (`.github/workflows/`)**: Hourly ingestion & agent workflow (`hourly_pipeline.yml`), daily + drift-triggered training workflow (`training_pipeline.yml`), and automated pytest CI (`ci.yml`).

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
```

Run initial historical backfill, model training, EDA/explainability generation, and agent cycle:

```bash
python scripts/run_backfill.py --days 120
python scripts/run_training.py
python scripts/run_agents.py
streamlit run app.py
```

## GitHub Actions & Streamlit Cloud Setup

Add the following repository secrets in GitHub Settings -> Secrets and variables -> Actions (and in Streamlit Community Cloud App Secrets):

- `OPENWEATHER_API_KEY`
- `AQICN_API_TOKEN`
- `HOPSWORKS_API_KEY`
- `HOPSWORKS_PROJECT`
- `HOPSWORKS_HOST`
- `GROQ_API_KEY`
