# Baseline forecasters: seasonal naive and LightGBM on lag features.
# They work on the target column in original units (kW).
from __future__ import annotations

import lightgbm as lgb
import numpy as np


def seasonal_naive(X_target: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """Repeat the last `season` hours. X_target: [N, L] -> [N, H]."""
    last = X_target[:, -season:]                  # [N, season]
    reps = int(np.ceil(horizon / season))
    return np.tile(last, (1, reps))[:, :horizon]  # [N, H]


def lag_features(X: np.ndarray, target_idx: int, lags: list[int]) -> np.ndarray:
    """Tabular features from a window X [N, L, C].

    target lags (1 = last hour) + last value of every channel
    (other meters and calendar sin/cos of the forecast origin hour).
    """
    target = X[:, :, target_idx]                          # [N, L]
    lag_cols = np.stack([target[:, -lag] for lag in lags], axis=1)
    stats = np.stack([target[:, -24:].mean(1), target[:, -168:].mean(1)], axis=1)
    return np.concatenate([lag_cols, stats, X[:, -1, :]], axis=1)


def fit_lightgbm(F_tr, y_tr, F_va, y_va, cfg: dict) -> list[lgb.LGBMRegressor]:
    """One small model per horizon step (direct strategy). y: [N, H]."""
    models = []
    for h in range(y_tr.shape[1]):
        m = lgb.LGBMRegressor(n_estimators=cfg["n_estimators"],
                              learning_rate=cfg["learning_rate"],
                              num_leaves=cfg["num_leaves"], verbose=-1)
        m.fit(F_tr, y_tr[:, h], eval_set=[(F_va, y_va[:, h])],
              callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)])
        models.append(m)
    return models


def predict_lightgbm(models: list[lgb.LGBMRegressor], F: np.ndarray) -> np.ndarray:
    return np.stack([m.predict(F) for m in models], axis=1)  # [N, H]
