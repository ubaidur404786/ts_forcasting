# Forecast-SEA saved bundle

Load with `torch.load('model_weights.pt', weights_only=True)` and rebuild
`ForecastSEA(config['model'], ...)` using `feature_schema.json`.
Inputs are scaled with `scaler.joblib` (fitted on the train split only).
Forecast = baseline + sum of MIL evidence. Evidence is a model-attributed driver,
not a root cause. Metrics in `metrics.json` are on the chronological test split (MW).
