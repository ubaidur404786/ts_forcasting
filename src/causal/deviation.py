# Deviation events on forecast residuals: past-only MAD z-score, two-sided CUSUM, grouping into events.
# Used by scripts/deviation.py. A flagged event is a statistical deviation, never a proven physical cause.
from __future__ import annotations

import numpy as np
import pandas as pd

MAD_TO_STD = 1.4826  # MAD * 1.4826 ~ std for Gaussian data


def mad_zscore(resid: pd.Series, window: int) -> pd.Series:
    """Robust z = (r - median) / (1.4826 * MAD), using only the previous `window` residuals (no look-ahead)."""
    past = resid.shift(1).rolling(window, min_periods=max(2, window // 4))
    med = past.median()
    mad = (resid.shift(1) - med).abs().rolling(window, min_periods=max(2, window // 4)).median()
    return (resid - med) / (MAD_TO_STD * mad).replace(0, np.nan)


def cusum(z: pd.Series, k: float, h: float) -> pd.DataFrame:
    """Two-sided CUSUM on standardized values. Alarm when S+ or S- exceeds h; both reset after an alarm."""
    sp = sn = 0.0
    pos, neg, alarm = [], [], []
    for v in z.fillna(0.0).to_numpy():
        sp, sn = max(0.0, sp + v - k), max(0.0, sn - v - k)
        hit = sp > h or sn > h
        pos.append(sp)
        neg.append(sn)
        alarm.append(hit)
        if hit:
            sp = sn = 0.0
    return pd.DataFrame({"cusum_pos": pos, "cusum_neg": neg, "cusum_alarm": alarm}, index=z.index)


def group_events(flag: pd.Series, score: pd.Series, max_gap: int, min_len: int) -> pd.DataFrame:
    """Merge flagged steps closer than `max_gap` into events: start, end, n_steps, severity (max |score|)."""
    idx = np.nonzero(flag.to_numpy())[0]
    cols = ["start", "end", "n_steps", "severity", "direction"]
    if len(idx) == 0:
        return pd.DataFrame(columns=cols)
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= max_gap:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    rows = []
    for g in groups:
        if len(g) < min_len:
            continue
        s = score.iloc[g[0]:g[-1] + 1]
        peak = s.abs().idxmax() if s.notna().any() else s.index[0]
        rows.append({"start": flag.index[g[0]], "end": flag.index[g[-1]], "n_steps": len(g),
                     "severity": float(abs(score.loc[peak])) if pd.notna(score.loc[peak]) else float("nan"),
                     "direction": "above" if score.loc[peak] > 0 else "below"})
    return pd.DataFrame(rows, columns=cols)


def deviation_frame(actual: pd.Series, forecast: pd.Series, cfg: dict) -> pd.DataFrame:
    """Per-step residual, MAD z, flags and CUSUM state. cfg keys: mad_window, z_threshold, cusum_k, cusum_h."""
    resid = actual - forecast
    z = mad_zscore(resid, cfg["mad_window"])
    out = pd.DataFrame({"actual": actual, "forecast": forecast, "residual": resid, "mad_z": z})
    out["z_flag"] = z.abs() > cfg["z_threshold"]
    return out.join(cusum(z, cfg["cusum_k"], cfg["cusum_h"]))
