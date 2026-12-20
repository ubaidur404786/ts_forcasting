# Forecast-SEA + EvidenceCast

**An interpretable time-series forecaster: every forecast comes with an exact, additive explanation.**

### ▶ Live demo: [tsforcasting-aq2v4svvwleycirnmzebgw.streamlit.app](https://tsforcasting-aq2v4svvwleycirnmzebgw.streamlit.app/)
Free Streamlit Cloud (CPU). If the app is asleep, the first visit takes about a minute to wake it up. A step-by-step **User guide** and a plain-English **FAQ** are inside the app.

![EvidenceCast: the story](app/static/guide/story.png)

| 1 · Forecast (next 24 h vs what happened) | 2 · Evidence (what pushed it up or down) |
|---|---|
| ![Forecast](app/static/guide/forecast.png) | ![Evidence](app/static/guide/evidence.png) |
| **3 · Investigate (surprises, what-if, candidate drivers)** | **Benchmark (honest comparison)** |
| ![Investigate](app/static/guide/investigate.png) | ![Benchmark](app/static/guide/benchmark.png) |

## The problem

Accurate forecasters are usually black boxes. When a grid operator or a facility manager sees "demand jumps tomorrow at 7 pm", they need to know **why** before they act. Explanations added afterwards, such as SHAP, LIME or attention maps, are approximations: they can disagree with the prediction they claim to explain, and nobody can check them.

## The solution

Forecast-SEA is built so that the explanation **is** the forecast:

```
forecast[h] = baseline[h] + Σ_c Σ_m evidence[h, c, m]
```

Each evidence value is a signed number tied to one input signal `c` and one slice of the past week `m`. It says how much that slice pushed forecast hour `h` up or down. The sum is exact, and a unit test enforces it. EvidenceCast, the Streamlit dashboard, turns this into a guided story: forecast, evidence, investigation, and an honest benchmark.

> Evidence is a *model-attributed driver*. It shows what the **model** relied on, not a proven real-world root cause.

It fits any hourly, multi-input forecast where people must trust and act on the result: energy demand, renewables output, retail demand, sensor loads, IT traffic and building energy.

## Architecture

![Model architecture](docs/img/model_architecture.svg)

A PatchTST-style encoder splits the last 168 h of each signal into patches, sharpens them with SEA-Net-style multi-scale convolutions and a 2-layer Transformer. The EvidenceCast MIL head then turns every (signal, patch) pair into one gated, signed contribution per forecast hour. Explanations come only from this evidence, never from attention weights.

**More detail:** the layer-by-layer breakdown is in [docs/architecture.md](docs/architecture.md). The end-to-end workflow diagram is in [docs/img/workflow.svg](docs/img/workflow.svg), and the dashboard walkthrough is in [docs/dashboard_guide.md](docs/dashboard_guide.md).

## Results (chronological test split, L = 168 h, H = 24 h)
Test-split metrics in original units, read from the saved result files.

**UCI Household Power (kW, 4,576 test windows)**

| Model | MAE | RMSE | MASE | sMAPE % |
|---|---|---|---|---|
| Seasonal naive 24 h | 0.510 | 0.759 | 0.770 | 49.1 |
| Seasonal naive 168 h | 0.554 | 0.800 | 0.836 | 54.6 |
| LightGBM (direct) | **0.418** | **0.571** | **0.631** | **45.2** |
| TCN | 0.428 | 0.579 | 0.646 | 46.3 |
| DLinear | 0.437 | 0.592 | 0.659 | 47.5 |
| Forecast-SEA | 0.439 | 0.594 | 0.663 | 48.2 |

**RTE national electricity consumption, France (MW, 2,605 test windows)**

| Model | MAE | RMSE | MASE | sMAPE % |
|---|---|---|---|---|
| Seasonal naive 24 h | 2,525 | 3,630 | 0.939 | 5.03 |
| Seasonal naive 168 h | 3,579 | 5,195 | 1.331 | 6.54 |
| LightGBM (direct) | 1,530 | 2,103 | 0.569 | 2.97 |
| TCN | 1,816 | 2,414 | 0.675 | 3.58 |
| DLinear | 1,465 | 2,107 | 0.545 | 2.85 |
| Forecast-SEA | **1,342** | **1,898** | **0.499** | **2.61** |

On the noisy single household, LightGBM is about 5% more accurate than Forecast-SEA. On the smoother national grid, Forecast-SEA is the most accurate of the six. In both cases it is the only model that explains every forecast exactly. Paris temperature stands in for national weather on RTE. The live demo has a **Dataset** switch for both models; a link such as `?dataset=force_rte` opens the French grid directly.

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
Raw data is not committed; the scripts recreate it. A small demo set (trained bundles, processed data, saved results) is committed so the live app works. See [docs/dashboard_guide.md](docs/dashboard_guide.md) and [docs/dataset_guide.md](docs/dataset_guide.md).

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
