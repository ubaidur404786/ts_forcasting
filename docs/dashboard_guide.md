# Dashboard guide (EvidenceCast)

Run: `.\.venv\Scripts\streamlit.exe run app/dashboard.py` (or `run_dashboard.bat`).
The dashboard loads a bundle from `models/saved/*` (weights loaded with `weights_only=True`). It never trains a model, never fits a scaler and never imports `src/training`.

| Page | Shows |
|---|---|
| 1 Overview | Dataset summary, saved test metrics, training metadata |
| 2 Forecast | 24 h forecast vs actual for a chosen window, plus the baseline term |
| 3 Evidence | Signed MIL evidence by channel, patch and horizon. The forecast equals baseline + Σ evidence |
| 4 Root Cause | Residual anomalies, counterfactual sensitivity and Granger screening, to give a human a place to start investigating |
| 5 Comparison | Saved test metrics of Forecast-SEA against the baselines |

How to read it:
- Evidence is a **model-attributed driver**. It shows what the model used for its forecast, not what caused the real-world outcome.
- Explanations come only from the MIL evidence. Attention weights are not used as explanations.
- The Root Cause tools are screening aids. Their output is a set of hypotheses for a human to check, not proven causes.
