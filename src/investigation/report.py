# Investigation report for one event: three rankings kept SEPARATE (MIL evidence, counterfactual, Granger).
# None of them is a physical cause. Used by scripts/investigate.py; render_html() writes a static page.
from __future__ import annotations

import html
import warnings

import numpy as np
import pandas as pd

from src.causal.counterfactual import channel_sensitivity
from src.causal.granger import granger_pvalue
from src.explainability.attribution import rank_channels
from src.inference.predict import Predictor

DISCLAIMER = ("Rankings are model-attributed drivers (MIL), model sensitivity (counterfactual) and "
              "statistical predictive precedence (Granger). None of them proves physical causality.")


def event_window(raw: pd.DataFrame, start: pd.Timestamp, lookback: int, horizon: int):
    """Past-only lookback ending just before `start`, plus the actual target hours from `start`."""
    i = raw.index.get_loc(start)
    if i < lookback:
        raise ValueError("not enough history before the event")
    return raw.iloc[i - lookback:i], raw.iloc[i:i + horizon]


def statistical_ranking(hist: pd.DataFrame, target: str, cols: list[str], maxlag: int, alpha: float) -> pd.DataFrame:
    """Granger p-value per channel on past-only history. Constant/failed channels get NaN."""
    rows = []
    for c in [c for c in cols if c != target]:
        p, lag = np.nan, None
        if hist[c].nunique() > 1:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p, lag = granger_pvalue(hist[[target, c]].dropna(), target, c, maxlag)
            except Exception:  # singular matrix etc.: report as untestable, not as a result
                pass
        rows.append({"channel": c, "p_value": p, "best_lag": lag})
    df = pd.DataFrame(rows)
    df["significant"] = df["p_value"] < alpha / max(len(df), 1)
    return df.sort_values("p_value", ignore_index=True, na_position="last")


def topk_overlap(a: list[str], b: list[str], k: int) -> float:
    """Share of the top-k channels two rankings agree on."""
    return len(set(a[:k]) & set(b[:k])) / k


def build_report(p: Predictor, raw: pd.DataFrame, start: pd.Timestamp, event: dict, cfg: dict,
                 bounds: dict | None, granger_hist: pd.DataFrame) -> dict:
    """Forecast vs actual for the event hours plus the three separate rankings."""
    L, H, feats = p.schema["lookback"], p.schema["horizon"], p.schema["features"]
    target = feats[p.schema["target_index"]]
    hist, fut = event_window(raw, start, L, H)
    out = p.predict(hist[feats])
    mil = rank_channels(out["evidence"], feats)  # [H, C, M] -> per-channel gross evidence
    cf = channel_sensitivity(p, hist[feats], strategy=cfg["cf_strategy"], bounds=bounds)
    st = statistical_ranking(granger_hist, target, feats, cfg["granger_maxlag"], cfg["granger_alpha"])
    k = cfg["top_k"]
    names = {"mil": list(mil["channel"]), "counterfactual": list(cf["channel"]),
             "statistical": list(st["channel"])}
    return {
        "event": event, "target": target, "disclaimer": DISCLAIMER,
        "forecast": {"time": [str(t) for t in fut.index], "actual": fut[target].tolist(),
                     "forecast": out["forecast"][:len(fut)].tolist(), "baseline": out["baseline"][:len(fut)].tolist()},
        "additivity_error": float(np.abs(out["baseline"] + out["evidence"].sum(axis=(1, 2)) - out["forecast"]).max()),
        "mil_ranking": mil.to_dict("records"),
        "counterfactual_ranking": cf.to_dict("records"), "counterfactual_strategy": cfg["cf_strategy"],
        "statistical_ranking": st.to_dict("records"),
        "agreement_topk": {"k": k,
                           "mil_vs_counterfactual": topk_overlap(names["mil"], names["counterfactual"], k),
                           "mil_vs_statistical": topk_overlap(names["mil"], names["statistical"], k),
                           "counterfactual_vs_statistical": topk_overlap(names["counterfactual"], names["statistical"], k)},
    }


def _table(rows: list[dict], cols: list[str]) -> str:
    """Plain HTML table; floats to 4 significant digits."""
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else html.escape(str(v))  # noqa: E731
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{fmt(r.get(c))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def render_html(rep: dict, top: int = 10) -> str:
    """Static, self-contained HTML; the three rankings stay in separate sections."""
    ev = rep["event"]
    fc = [dict(zip(("time", "actual", "forecast", "baseline"), r)) for r in zip(*rep["forecast"].values())]
    a = rep["agreement_topk"]
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Investigation {html.escape(str(ev.get('start')))}</title>
<style>body{{font-family:sans-serif;max-width:900px;margin:2em auto}}table{{border-collapse:collapse;margin:.5em 0 1.5em}}
td,th{{border:1px solid #ccc;padding:3px 8px;text-align:right}}.note{{background:#fff4d6;padding:.6em}}</style></head><body>
<h1>Investigation: {html.escape(rep['target'])} event at {html.escape(str(ev.get('start')))}</h1>
<p class="note">{html.escape(rep['disclaimer'])}</p>
<p>Event: {html.escape(str(ev))}</p><p>Additivity check |baseline + Σevidence − forecast| max = {rep['additivity_error']:.2e}</p>
<h2>Forecast vs actual</h2>{_table(fc, ['time', 'actual', 'forecast', 'baseline'])}
<h2>1. MIL evidence (model-attributed drivers)</h2>{_table(rep['mil_ranking'][:top], ['channel', 'gross', 'total', 'positive', 'negative'])}
<h2>2. Counterfactual sensitivity ({html.escape(rep['counterfactual_strategy'])} replacement)</h2>{_table(rep['counterfactual_ranking'][:top], ['channel', 'sensitivity_kw'])}
<p>sensitivity in target units (column name kept for compatibility).</p>
<h2>3. Statistical (Granger, past-only, Bonferroni)</h2>{_table(rep['statistical_ranking'][:top], ['channel', 'p_value', 'best_lag', 'significant'])}
<h2>Agreement (top-{a['k']} overlap, rankings are not merged)</h2>
<p>MIL vs CF {a['mil_vs_counterfactual']:.2f} · MIL vs statistical {a['mil_vs_statistical']:.2f} · CF vs statistical {a['counterfactual_vs_statistical']:.2f}</p>
</body></html>"""
