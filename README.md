# Forecast-SEA + EvidenceCast

**An interpretable multivariate time-series forecaster: every forecast comes with an exact, additive explanation.**

Forecast-SEA is the model. It predicts the next 24 hours from the last 168 hours of several input series. EvidenceCast is a local Streamlit dashboard. It loads the saved model and shows forecasts, the inputs that drove them, and root-cause exploration tools. Everything runs on one laptop GPU (RTX 3050, 6 GB) with no cloud services. This is a portfolio project and has not been deployed anywhere.

## What problem does it solve?

Accurate forecasters are usually black boxes. Explanations added afterwards, such as SHAP, LIME or attention maps, are approximations that can disagree with the actual prediction. Forecast-SEA is built so that the explanation **is** the forecast:

```
forecast[h] = baseline[h] + Σ_c Σ_m evidence[h, c, m]
```

Each evidence value is a signed number. It belongs to one input channel `c` and one time window `m`, and it says how much that window pushed forecast hour `h` up or down. The sum is exact, and a unit test enforces it.

### Where this kind of model fits
Any hourly forecast with several inputs where people must **trust and act on** the result:

| Domain | Example forecast | What the evidence answers |
|---|---|---|
| Energy and utilities | Day-ahead demand for a grid or a household | Is tomorrow's peak driven by temperature, the weekday pattern or a recent trend? |
| Renewables | Solar or wind output | Which weather input and which time window moved the forecast? |
| Retail and supply chain | Hourly demand per store | Did promotions, the calendar or recent sales drive the spike? |
| IoT and industry | Sensor load, machine temperature | Which sensor is pushing the forecast toward an alarm? |
| IT operations | Server load, traffic, call volume | Is the surge seasonal or caused by a recent change? |
| Smart buildings | HVAC and energy use | How much does outdoor temperature add compared with occupancy? |

> Evidence is a *model-attributed driver*. It shows what the **model** relied on, not a proven real-world root cause. The root-cause pages are tools for exploring hypotheses.

## Architecture

![Model architecture](docs/img/model_architecture.svg)

1. **Patching:** the input `[B, L, C]` is split into overlapping patches per channel (length 24, stride 12), giving M = 13.
2. **Patch embedding:** a linear layer from P to D (D = 64), plus learned positions.
3. **SEA-Net-style multi-scale convolution:** convolutions with kernels 3, 5 and 7 are averaged, then a residual connection and LayerNorm.
4. **Transformer encoder:** 2 layers, 4 heads (PatchTST style). Output `z: [B, C, M, D]`.
5. **EvidenceCast MIL head:** each (channel, patch) pair is an instance. A sigmoid **gate** multiplies a signed **contribution** for each horizon step, giving evidence `[B, H, C, M]`.
6. **Forecast:** baseline (the last value) plus the sum of all evidence.

Explanations come only from the MIL evidence, never from attention weights. Details: [docs/architecture.md](docs/architecture.md).

## End-to-end workflow

![Workflow](docs/img/workflow.svg)

1. **Data:** download, then prepare. The split is chronological and the scaler is fitted on the training data only.
2. **Training:** a smoke test, then full training with early stopping.
3. **Evaluation:** the baselines and the full evaluation.
4. **Saved bundle:** `model_weights.pt`, `config.json`, `scaler.joblib`, `feature_schema.json`, `metrics.json`, `training_metadata.json` and `README.md`.
5. **Prediction and dashboard:** prediction, explanation, and the dashboard. The dashboard never imports training code and loads weights with `weights_only=True`.

## Results (chronological test split, L = 168 h, H = 24 h)
These are test-split metrics in original units, after undoing the scaling.

**UCI Household Power (kW, 4,576 test windows)**

| Model | MAE | RMSE | MASE | sMAPE % |
|---|---|---|---|---|
| Seasonal naive 24 h | 0.510 | 0.759 | 0.770 | 49.1 |
| Seasonal naive 168 h | 0.554 | 0.800 | 0.836 | 54.6 |
| LightGBM (direct) | **0.418** | **0.571** | **0.631** | **45.2** |
| Forecast-SEA | 0.439 | 0.594 | 0.663 | 48.2 |

LightGBM is slightly more accurate. Forecast-SEA beats both seasonal-naive baselines and is within about 5% of LightGBM on MAE. It also gives an exact additive explanation.

**RTE national electricity consumption, France (MW, 2,605 test windows)**

| Model | MAE | RMSE | MASE | sMAPE % |
|---|---|---|---|---|
| Forecast-SEA | 1,342 | 1,898 | 0.499 | 2.61 |

No baselines have been run on RTE yet. Paris temperature stands in for national weather.

### Dashboard (UCI model)
A guided, dark-themed Streamlit app that tells the story in order: **The story → 1 Forecast → 2 Evidence → 3 Investigate → Benchmark → How it works**. Amber = evidence pushing the forecast up, teal = pushing it down.

![Story](docs/img/story.png)

| 1 · Forecast (hour-by-hour waterfall) | 2 · Evidence (signals × past-week heatmap) |
|---|---|
| ![Forecast](docs/img/forecast.png) | ![Evidence](docs/img/evidence.png) |
| **3 · Investigate (what-if removal, anomalies, Granger)** | **Benchmark (honest comparison)** |
| ![Investigate](docs/img/investigate.png) | ![Benchmark](docs/img/benchmark.png) |

## Quick start
Installation: [docs/setup.md](docs/setup.md) (Python 3.11, optional CUDA GPU).
```powershell
.\.venv\Scripts\python.exe scripts/check_env.py
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe scripts/train.py --config configs/models/forecast_sea.yaml --smoke
.\.venv\Scripts\python.exe scripts/evaluate.py --model lightgbm
.\.venv\Scripts\streamlit.exe run app/dashboard.py
```
Data, models and artifacts are not committed; the scripts recreate them. See [docs/dashboard_guide.md](docs/dashboard_guide.md) and [docs/dataset_guide.md](docs/dataset_guide.md).

## Project layout
```
configs/  YAML settings        scripts/  CLI entry points
src/      data, models, training, explainability, causal tools
app/      Streamlit dashboard (inference only)
api/      FastAPI service (inference only)
tests/    pytest suite (includes the forecast == baseline + Σ evidence check)
docs/     guides and diagrams
```

## Tests
`.\.venv\Scripts\python.exe -m pytest -q`: 70 passed locally. CI (GitHub Actions, CPU) runs the same suite; bundle-dependent API tests skip there.

## Docker and CI
See [docs/deployment.md](docs/deployment.md).

## References
- **Sea-Net (the author's paper):** *Sea-Net: A Small and Inherently Interpretable Neural Network for Time Series Classification.* [arXiv:2610.17939](https://arxiv.org/abs/2610.17939). This is the source of the MIL-based evidence idea behind the EvidenceCast head and of the multi-scale convolution block. Forecast-SEA adapts these ideas from classification to forecasting.
- **PatchTST:** Nie et al. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.* ICLR 2023. [arXiv:2211.14730](https://arxiv.org/abs/2211.14730).
- **Attention-based MIL:** Ilse, Tomczak, Welling. *Attention-based Deep Multiple Instance Learning.* ICML 2018. [arXiv:1802.04712](https://arxiv.org/abs/1802.04712).

## Data licences
- UCI Individual Household Electric Power Consumption: CC BY 4.0.
- RTE eCO2mix via ODRE: Licence Ouverte / Etalab 2.0 (attribution: RTE).

This is an independent project, not affiliated with RTE, EDF, SNCF or UCI.
