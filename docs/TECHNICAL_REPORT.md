# Technical Report: Karachi 24-Hour Weather & US-EPA AQI Forecasting System

## 1. System Scope & Target City
The system forecasts six meteorological and air-quality metric groups 24 hours ahead for **Karachi, Pakistan** (`24.8607 N, 67.0011 E`, `Asia/Karachi` / UTC+5):

1. **Air Quality Index (`aqi`)** — Strictly normalized to the **US-EPA 0–500 scale** (2024 PM2.5 breakpoint revision).
2. **Temperature (`temperature_c`)** — °C.
3. **Precipitation (`precipitation_mm`, `rain_probability_pct`)** — Hourly rainfall depth and precipitation probability.
4. **Relative Humidity (`humidity_pct`)** — %.
5. **UV Index (`uv_index`)** — Solar ultraviolet exposure index.
6. **Wind (`wind_speed_kmh`, `wind_direction_deg`)** — Speed in km/h and 0–360° bearing modeled through orthogonal sine/cosine components (`wind_dir_sin`, `wind_dir_cos`) to eliminate wrap-around discontinuity near 0°/360°.

---

## 2. Data Sources, Source Fusion & Imputation

### 2.1 Multi-Source Ingestion & US-EPA AQI Harmonization
Three complementary feeds are combined on an hourly UTC grid:

- **OpenWeatherMap (`/data/2.5/weather`, `/data/2.5/forecast`, `/data/2.5/air_pollution`, `/data/2.5/air_pollution/history`)**: Supplies ground-interpolated surface meteorology, 3-hour precipitation probability (`pop`), and raw pollutant concentrations (`pm2_5`, `pm10`, `no2`, `so2`, `o3`, `co` in µg/m³). Because OpenWeather reports a coarse 1–5 qualitative index, raw pollutant concentrations are converted to the **0–500 US-EPA AQI** via piecewise-linear EPA breakpoint interpolation in `domain/epa_aqi.py`.
- **AQICN / WAQI (`/feed/geo:24.8607;67.0011/`)**: Provides Karachi ground monitoring US-EPA AQI (0–500) and station pollutant sub-indices.
- **Open-Meteo (`forecast`, `archive`, `air-quality`)**: Supplies continuous hourly weather, solar shortwave radiation / UV index, precipitation probability, and historical pollutant archives (`us_aqi`, `pm2_5`, `pm10`, `no2`, `o3`, `so2`, `co`). This ensures reproducible historical backfill on free API tiers.

### 2.2 Time-Alignment & Fusion Strategy
- Every feed is floored to `timestamp_utc` (`1h` frequency).
- Raw source columns (`owm_*`, `aqicn_*`, `openmeteo_*`) are retained alongside fused canonical columns, plus `aqi_source_spread` (`max - min` across active AQI sources) and `active_sources_count`.
- **AQI fusion**: Weighted blend (`0.55` AQICN + `0.30` OpenWeather EPA-converted + `0.15` Open-Meteo EPA), re-normalized over whichever sources responded.
- **Wind bearing fusion**: Vector-averaged using weighted `atan2(sum(w * sin), sum(w * cos))` so bearings near `355°` and `5°` fuse to `0°` rather than `180°`.

### 2.3 Three-Tier Missingness Imputation
Implemented in `data/imputation.py`:
1. **Tier 1 (Gaps <= 3h)**: Time-indexed linear interpolation for scalar signals; circular sin/cos interpolation for `wind_direction_deg`; non-negative clamping for precipitation.
2. **Tier 2 (Gaps 4h–24h)**: Trailing 14-day same-hour-of-day (PKT) median to preserve Karachi's coastal sea-breeze and rush-hour particulate cycles.
3. **Tier 3 (Outages > 24h / cold start)**: Monthly Karachi climatology fallback table, combined with physical night-time UV zeroing (`19:00–05:00 PKT`) and explicit `imputed_flag` / `imputed_feature_count` audit columns.

---

## 3. Historical Backfill & Exploratory Data Analysis (EDA)

A 90-day historical backfill (`2026-09-12` to `2026-12-11` UTC) yielded **2,179 hourly records** (`2,155` trainable rows with valid 24h-shifted targets, `24` newest hours isolated strictly for inference, `0` unrecovered missing values).

Key EDA findings from `artifacts/eda/eda_summary.json`:

| Metric | Mean | Std | Min | Median | Max | Skew |
|---|---:|---:|---:|---:|---:|---:|
| `aqi` (US EPA) | 93.04 | 20.86 | 60.00 | 88.00 | 177.00 | 1.34 |
| `temperature_c` | 27.45 | 3.72 | 18.00 | 27.30 | 37.20 | 0.02 |
| `precipitation_mm` | 0.004 | 0.054 | 0.00 | 0.00 | 1.80 | 27.25 |
| `rain_probability_pct` | 4.98 | 12.41 | 0.00 | 0.20 | 85.00 | 4.88 |
| `humidity_pct` | 61.98 | 22.76 | 10.00 | 66.00 | 99.00 | -0.45 |
| `uv_index` | 2.33 | 3.16 | 0.00 | 0.01 | 10.05 | 0.98 |
| `wind_speed_kmh` | 9.01 | 3.55 | 0.30 | 8.90 | 19.90 | 0.36 |
| `pm2_5` (µg/m³) | 31.12 | 13.58 | 8.60 | 28.50 | 111.80 | 2.00 |

- **US-EPA AQI Category Breakdown (2,179 hours)**: `Moderate` = 1,547 h (71.0%), `Unhealthy for Sensitive Groups` = 578 h (26.5%), `Unhealthy` = 54 h (2.5%).
- **Seasonality**: September–October exhibits warm humid coastal SW flow (`~30°C`, `70–85%` RH, lower AQI), shifting in late November–December toward cooler, drier NE land breeze (`~20°C`, `35–55%` RH) and boundary-layer particulate accumulation (`AQI` up to `177`).

---

## 4. Model Choices, Validation & Benchmark Results

All targets are trained on **129 engineered features** (cyclical PKT hour/day/month, 1h/3h/6h/12h/24h lags, 1h/3h/6h rates of change, 6h/24h rolling mean & std, dew point, heat index, wind `u`/`v` components) using a chronological split (`1,681` train rows, `426` validation rows) with a **24-hour purge gap** between train and validation to eliminate 24h target overlap.

Four model families were benchmarked against the **24h persistence baseline** (`y_hat(t+24) = y(t)`):
- **Statistical**: `SARIMAX(1,0,1)x(1,0,0,24)` with `trend="c"` and standardized diurnal/synoptic exogenous predictors.
- **Classical Linear**: `RidgeCV` (`alphas=(1, 10, 50, 200, 500, 1000)`).
- **Classical Tree**: `RandomForestRegressor` (`n_estimators=180`, `max_depth=14`, `min_samples_leaf=3`).
- **Deep Learning**: 2-layer PyTorch `LSTM` over 12-step feature sequences (`hidden_dim=48`, AdamW).

| Target | Baseline RMSE (24h Persist) | Best Model | Best RMSE | Best MAE | Best R² | Beats Baseline |
|---|---:|---|---:|---:|---:|---|
| `aqi` | 24.8216 | `ridge` | 20.7687 | 14.6192 | 0.4112 | Yes (-16.3%) |
| `temperature_c` | 1.3630 | `sarimax` | 1.5337 | 1.1617 | 0.7693 | No (seasonal cooling trend) |
| `precipitation_mm` | 0.0247 | `lstm` | 0.0206 | 0.0042 | -0.2284 | Yes (-16.6%) |
| `rain_probability_pct` | 11.0028 | `random_forest` | 8.4033 | 4.3807 | -0.0253 | Yes (-23.6%) |
| `humidity_pct` | 17.2455 | `sarimax` | 17.4540 | 15.1282 | 0.4569 | Near parity (+1.2%) |
| `uv_index` | 0.3172 | `sarimax` | 0.3148 | 0.1040 | 0.9856 | Yes (-0.8%) |
| `wind_speed_kmh` | 2.9993 | `random_forest` | 2.7561 | 2.3011 | 0.1334 | Yes (-8.1%) |
| `wind_direction_deg` | 57.4372 | `ridge` | 64.6926 | 49.6428 | 0.2409 | No (wind regime shift) |

Champion-challenger gating ensures an already-registered champion is replaced only when a challenger achieves strictly lower validation RMSE.

### Explainability (SHAP & LIME)
Using `artifacts/explainability/explanations.json`, both global/local **SHAP** and local **LIME** attributions align with Karachi meteorology. For example, on `aqi` (`ridge` v3), top global SHAP drivers were `uv_index_roll_mean_24h` (mean `|SHAP|` = 6.24), `uv_index_roll_std_24h` (5.68), `aqi_roll_mean_24h` (5.36), zonal wind `wind_u` (5.32), and `surface_pressure_hpa` (4.74), capturing boundary-layer dispersion and sea-breeze ventilation.

---

## 5. Issues Encountered & Engineering Fixes

1. **SARIMAX Mean Decay (`trend="n"` default)**: Initial SARIMAX validation runs produced high errors (`9.93 °C` RMSE on temperature, `42.79%` RMSE on humidity) because `statsmodels.SARIMAX` defaults to no intercept (`trend="n"`), pulling multi-step forecasts toward zero when exogenous inputs are zero-centered. Adding `trend="c"` immediately reduced SARIMAX temperature RMSE to `1.53 °C` (`R² = 0.769`) and humidity RMSE to `17.45%` (`R² = 0.457`).
2. **Seasonal Out-of-Range Drift in Tree/Linear Models**: Because Karachi cools sharply from September (`~32°C`) to December (`~20°C`), direct level regression under-extrapolates on December validation rows. Wrapping seasonal targets (`temperature_c`, `humidity_pct`, `wind_dir_sin`, `wind_dir_cos`) in `ResidualForecaster` (predicting 24h delta over current observation) anchors predictions to live synoptic regimes.
3. **Small-Sample PSI Variance**: In 48-hour live drift windows, fixed 10-bin quantiles caused occasional empty-bin false positives on stationary normal samples (`PSI = 0.267 > 0.25`). Switching `compute_psi` to adaptive bin counts (`max(4, min(10, n // 8))`) with Laplace smoothing (`+0.5`) eliminated spurious noise triggers.
4. **Pandas 3.x Array Type & Fragmentation**: `pd.to_numeric(list)` in Pandas 3.1 returns a NumPy `ndarray` without `.fillna()`/`.combine_first()`. Wrapping API response arrays in `pd.Series` fixed historical Open-Meteo ingestion, and batching engineered lag columns via `pd.concat` removed all 96 DataFrame fragmentation warnings.

---

## 6. Agent Layer Performance, Drift & Monitoring

The 4-node LangGraph `StateGraph` (`forecast_agent -> alert_agent -> weather_report_agent -> drift_agent`) ran end-to-end on the trained Karachi models:
- **Forecast Agent**: Produced `192` ledger entries (`24` hours × `8` metrics) with Karachi 24h projections (`AQI 63.9–88.8`, `Temp 23.0–29.4 °C`, `Humidity 29.6–66.7%`, `UV max 4.85`, `Wind 7.0–11.0 km/h`).
- **Alert & Weather Report Agents**: Fixed hazard rules evaluated all 6 metric groups (`overall_level: normal` on the mild Dec 11 forecast; verified `emergency`/`warning`/`advisory` triggers across all 6 metrics in unit tests). When `GROQ_API_KEY` is unset or Groq raises an exception, `GroqAgentClient` cleanly triggers deterministic audience-segmented JSON and editorial templates in `< 0.05 ms` and records both `agent_call_log` and `agent_failure_log` entries for auditability.
- **Drift Agent**: On the `Sep–Dec` reference vs `Dec 9–11` live window, PSI correctly flagged seasonal regime shift on `aqi` (`1.477`), `pm2_5` (`1.239`), `temperature_c` (`1.177`), `humidity_pct` (`0.800`), and `uv_index` (`0.486`) while keeping stationary `precipitation_mm` (`0.000`), `rain_probability_pct` (`0.051`), and `wind_speed_kmh` (`0.082`) non-drifted, setting `retrain_requested = True` for CI dispatch.
