# Threshold alerts from rolling metrics and PSI. Alerts are reported only: nothing retrains automatically.
from __future__ import annotations

import math


def metric_alerts(latest: dict[str, float], reference_mae: float, ratio: float) -> list[dict]:
    """Alert when the latest rolling MAE exceeds `ratio` x the bundle's held-out test MAE."""
    mae = latest.get("mae", float("nan"))
    if math.isnan(mae) or mae <= ratio * reference_mae:
        return []
    return [{"kind": "error", "metric": "rolling_mae", "value": mae,
             "threshold": ratio * reference_mae, "message": f"rolling MAE {mae:.3f} > {ratio}x test MAE"}]


def drift_alerts(psis: dict[str, float], warn: float, alert: float) -> list[dict]:
    """PSI >= warn -> 'warning', >= alert -> 'alert' (common rule of thumb 0.1 / 0.25)."""
    out = []
    for col, v in psis.items():
        if math.isnan(v) or v < warn:
            continue
        level = "alert" if v >= alert else "warning"
        out.append({"kind": "drift", "level": level, "feature": col, "psi": v})
    return sorted(out, key=lambda a: a["psi"], reverse=True)
