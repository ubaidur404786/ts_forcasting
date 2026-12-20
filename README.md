# Forecast-SEA + EvidenceCast

An interpretable multivariate time-series forecasting engine (Forecast-SEA) and a local
dashboard (EvidenceCast) built independently on public datasets. It runs on a single laptop GPU
(RTX 3050, 6 GB). This is a portfolio project, not a research paper, and has not been deployed anywhere.

## Architecture (short)
Input `[B, L, C]` → per-channel overlapping patches `[B, C, M, D]` → small PatchTST-style
Transformer + SEA-Net-style multi-scale convs → every (channel, patch) is a MIL instance →
per-horizon gate × signed contribution = evidence `[B, H, C, M]` →
`forecast[h] = baseline[h] + Σ evidence[h, c, m]` (enforced by a test).
The forecast is built from the evidence, so the explanation matches the prediction exactly.
Evidence is a *model-attributed driver*, not a root cause. See [docs/architecture.md](docs/architecture.md).

## Results (chronological test split, L=168 h, H=24 h)
Measured on the test split in the original units, after undoing the scaling.

**UCI Household Power (kW, 4,576 test windows)**

| Model | MAE | RMSE | MASE | sMAPE % |
|---|---|---|---|---|
| Seasonal naive 24 h | 0.510 | 0.759 | 0.770 | 49.1 |
| Seasonal naive 168 h | 0.554 | 0.800 | 0.836 | 54.6 |
| LightGBM (direct) | **0.418** | **0.571** | **0.631** | **45.2** |
| Forecast-SEA | 0.439 | 0.594 | 0.663 | 48.2 |

LightGBM slightly beats Forecast-SEA here. Forecast-SEA's benefit is its exact additive explanation, not its accuracy.

**RTE / FORCE national consumption (MW, 2,605 test windows)**

| Model | MAE | RMSE | MASE | sMAPE % |
|---|---|---|---|---|
| Forecast-SEA | 1,342 | 1,898 | 0.499 | 2.61 |

No baselines have been run on RTE yet. The model uses Paris temperature as a proxy for national weather.

## Screenshots (UCI model)
| Forecast | Evidence |
|---|---|
| ![Forecast](docs/img/forecast.png) | ![Evidence](docs/img/evidence.png) |
| ![Overview](docs/img/overview.png) | ![Root cause](docs/img/root_cause.png) |

## Quick start
See [docs/setup.md](docs/setup.md) for installation.
```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe scripts/train.py --config configs/models/forecast_sea.yaml --smoke
.\.venv\Scripts\python.exe scripts/evaluate.py --model lightgbm
.\.venv\Scripts\streamlit.exe run app/dashboard.py
```
The dashboard only loads saved bundles from `models/saved/`. It never trains a model or fits a scaler.
See [docs/dashboard_guide.md](docs/dashboard_guide.md) and [docs/dataset_guide.md](docs/dataset_guide.md).

## Tests
`.\.venv\Scripts\python.exe -m pytest -q`: 29 passed.

## Data licences
- UCI Individual Household Electric Power Consumption: CC BY 4.0.
- RTE eCO2mix via ODRE: Licence Ouverte / Etalab 2.0 (attribution: RTE). Details in [docs/dataset_guide.md](docs/dataset_guide.md).
