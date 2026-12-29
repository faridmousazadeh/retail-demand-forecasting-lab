# Retail Demand Forecast: local trained-model inference API

This service loads the same published, trained GradientBoostingRegressor tree artifact used by the interactive dashboard and performs actual model inference in pure Python. No pickle loader or scikit-learn runtime is needed for inference. It runs locally; the public static dashboard is not itself a hosted FastAPI server.

## Run locally

```shell
cd retail_api
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python verify_published_data.py
python -m uvicorn retail_api:app --host 127.0.0.1 --port 8000
```

Interactive local API docs: http://127.0.0.1:8000/docs

Default published data directory: `docs/data`. To select a different complete artifact/snapshot directory, set `RETAIL_DATA_DIR` before launching. It must contain `model.json`, `metrics.json`, and `replay.json`. A process retains the exact model artifact it first loads; restart deliberately to load a new artifact.

| Endpoint | Purpose |
|---|---|
| GET /health | Checks exported-asset availability, reports the actual model type, features and SHA-256. Missing/invalid model returns 503. |
| POST /predict | Actual trained-model inference for a validated feature vector. Bad input returns 422, missing/invalid model 503. |
| GET /metrics | Published reported historical evaluation and provenance. |
| GET /monitoring | Recalculates actual artifact predictions and verifies parity against saved sample, computes paired sample errors, monthly/SKU segments and feature ranges; no live drift/SLA claim. |

All endpoints are also available with the prefix `/v1`. The `features` array must follow the exact model contract: `sku_index,day_of_week,month,day_of_month,lag_1,lag_7,lag_14,lag_28,rolling_mean_7,rolling_mean_28,rolling_std_7,rolling_std_28`. Day of week is Monday=0. Lag features must be whole counts, and all history inputs are bounded at 10,000,000 for validation; supply actual historical lag/rolling statistics; arbitrary inputs are hypothetical, not market or inventory observations. The response is in daily units and is nonnegative. Use a feature vector copied from a real published replay row for a reproducible request; the API rejects unsupported values rather than silently inventing a history.

Each tree traversal converts inputs to IEEE-754 binary32 before comparing against exported split thresholds, matching scikit-learn tree inference. Outputs sum the initial prediction and the learning-rate-scaled terminal values, then clip at zero. The model artifact is validated as a tree rather than executable code. Domain checks reject unknown declared SKU indices when the artifact declares known indices. Replay records must match their SKU and date-derived features. Monitoring returns unavailable or an error on missing/mismatched snapshots and computes errors only against correctly paired records. If training-reference mean, standard deviation and range summaries exist, monitoring also reports historical lag/rolling-feature standardized sample mean differences and fractions outside training ranges. Where historical PSI reference histogram summaries exist, monitoring independently recomputes holdout bins and PSI. These are retrospective descriptive checks, not formal live drift tests.

Unit tests intentionally use explicitly synthetic fixtures for malformed input and deterministic model behavior. The published-data verification independently checks all genuine parity rows via the API. Historical monitoring is not real-time ingestion, predictive drift detection, or production SLA validation. No production hosting is configured; the development server binds only to loopback.
