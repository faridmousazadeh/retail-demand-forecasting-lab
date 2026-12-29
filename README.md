# Retail Demand Forecasting Lab

**Independent AI-assisted machine-learning engineering portfolio showcase for Farid Mousazadeh.** This project is not presented as completed Syracuse coursework. It is a new, reproducible system that trains a real model, exports a model artifact, deploys that artifact to a responsive web application, exposes a local HTTP API, and checks inference parity, data validation, historical evaluation, and feature drift.

[**Open the interactive model demo**](https://faridmousazadeh.github.io/retail-demand-forecasting-lab/) · [Main portfolio](https://faridmousazadeh.github.io/syracuse-applied-data-science-portfolio/) · [API run instructions](retail_api/README.md)

## Result: absolute-error improvement, but model risk remains

On the untouched chronological test set, the fitted 120-tree gradient boosting model reduced MAE by **14.50%** relative to the validation-selected 28-day trailing mean. It performed **5.33% worse on RMSE** and underpredicted aggregate sales substantially. This is a meaningful example of objective selection and the need to monitor failures, not proof of production inventory performance.

| Held-out metric (1,656 SKU-days) | Fitted gradient boosting | 28-day trailing mean |
|---|---:|---:|
| MAE (units) | 59.8511 | 70.0044 |
| RMSE (units) | 210.2735 | 199.6280 |
| WAPE | 82.49% | 96.48% |
| Bias (predicted − actual units/SKU-day) | −48.3806 | −4.5459 |
| Sum of forecast units | 40,037.67 | 112,628.00 |
| Actual units (same test set) | 120,156 | 120,156 |

The model optimizes absolute error, which tends toward median predictions and can miss large wholesale spikes. **Do not deploy this model for automated reordering or aggregate stock planning.** The safe engineering decision is to treat this as a reproducible prototype, investigate costly underforecasting, and evaluate decision-specific loss before any future operational use.

## Data card

**Source**: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. DOI [10.24432/C5BW33](https://doi.org/10.24432/C5BW33). [Official dataset](https://archive.ics.uci.edu/dataset/352/online+retail); [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Source contains 541,909 historical transaction rows. The pipeline reads only needed fields, filters to 482,209 positive-quantity, positive-price, non-cancelled UK merchandise rows through December 8, 2011, selects 24 products using training-period units only, and aggregates to SKU-day sales. All distributed derived data are aggregate SKU-day values, SKU identifiers and names, model parameters and metrics. Customer identifiers and raw invoice lines are not retained or redistributed. Derived data are attributed to the original CC BY 4.0 source; changes include filtering, aggregation, zero-filling, feature engineering and calculations. No claim that historical sales represent unconstrained demand or today's retail operations.

## Leakage-safe evaluation

| Split | Dates | SKU-days |
|---|---|---:|
| Train | Dec 29, 2010–Jul 31, 2011 | 5,160 |
| Validation | Aug 1–Sep 30, 2011 | 1,464 |
| Test | Oct 1–Dec 8, 2011 | 1,656 |

Past-day lag and rolling features are shifted by one day and combine with forecast-date calendar features. Products are selected using training only; candidates and baselines are compared on validation MAE. The chosen model (120 trees, depth 3, learning rate 0.05, absolute-error loss) is refit on train + validation before the heldout test is evaluated. Rolling one-day-ahead inputs use observed earlier days. No future labels enter features; the evaluation is not a multi-day open-loop forecast.

## Architecture

```
Public UCI dataset -> filter/aggregate SKU-day units -> time-split feature pipeline
                  -> select on validation -> frozen gradient boosting model
                  -> held-out evaluation + feature PSI + exported model JSON
                                     |                  |
                          GitHub Pages browser     Local FastAPI
                           real JS inference       identical artifact
                                     |                  |
                           8 Node tests          9 Python unit tests
                                     +------ CI + actual replay parity ----+
```

The public website loads the fitted artifact and evaluates all 120 trees in JavaScript with sklearn-compatible float32 routing. Browser inference is real and deployed, not a lookup of precomputed predictions. The replay provides actual held-out feature vectors for demonstration and validation. Editable inputs are clearly marked hypothetical and do not show historical ground truth after a change. Feature range warnings use train + validation reference values. Historical diagnostics include monthly and per-SKU slices and PSI with deduplicated reference deciles and 0.5 smoothing counts; calendar drift is expected across date splits. No current POS feed, remote inference API, scheduled alerts, autonomous decisions, or production SLA is claimed.

## Reproduce locally

```bash
python -m venv .venv
# Activate the environment: source .venv/bin/activate (PowerShell: .venv\Scripts\Activate.ps1)
python -m pip install -r training/requirements.txt
python training/train_retail.py --output training/output
```

Trainer retrieves the licensed original UCI archive temporarily and generates aggregate artifacts. The expected archive fingerprint, retrained model parameters, evaluation details and sklearn version are documented in the published metrics. Inspect the CLI with `python training/train_retail.py --help` before rerunning. Use the committed artifacts in `docs/data/` for local serving; compare freshly generated output before replacing published files.

```bash
python -m pip install -r retail_api/requirements.txt
(cd retail_api && python -m unittest -v && python verify_published_data.py)
node --test tests/test_model.cjs
(cd retail_api && python -m uvicorn retail_api:app --host 127.0.0.1 --port 8000)
```

Visit http://127.0.0.1:8000/docs for FastAPI/OpenAPI examples. To preview the browser app locally, run `python -m http.server 8080 --directory docs` and open http://127.0.0.1:8080 . GitHub Actions runs read-only Python and Node checks on changes. A model hash and all holdout values are recorded; parity was checked against all 1,656 real holdout inputs.

## Limitations and future work

- One retailer/period, 24 training-selected high-volume products; no generalization to current stores demonstrated.
- Observed sales are not latent demand. A zero can reflect closure, lack of sales or stockout. Returns were excluded, not netted. No stock on hand, promotional data, pricing policy, delivery lead times or wholesale order tags available.
- The 28-day baseline wins on RMSE and aggregate bias; use business-specific cost functions, demand censoring and multi-horizon evaluation before considering operational deployment.
- A production service would additionally need fresh lawful data ingestion, monitoring with observed labels, authentication where necessary, request budgets and operational controls.
