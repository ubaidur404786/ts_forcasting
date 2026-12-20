# Granger tests (statsmodels): does past X improve prediction of the target beyond its own past?
# Label: "candidate causal driver" only — Granger is predictive, not proof of cause.
# Use: granger_table(df, target, candidates, maxlag, alpha).
import warnings

import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests


def granger_pvalue(df: pd.DataFrame, target: str, cause: str, maxlag: int) -> tuple[float, int]:
    """Smallest ssr F-test p-value over lags 1..maxlag, and the lag where it occurs."""
    data = df[[target, cause]].dropna().diff().dropna()  # differencing: rough stationarity
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = grangercausalitytests(data, maxlag=maxlag)  # statsmodels 0.15: no verbose arg
    pvals = {lag: r[0]["ssr_ftest"][1] for lag, r in res.items()}
    best = min(pvals, key=pvals.get)
    return float(pvals[best]), int(best)


def granger_table(df: pd.DataFrame, target: str, candidates: list[str], maxlag: int,
                  alpha: float) -> pd.DataFrame:
    """One row per candidate. Bonferroni over candidates since we test several."""
    rows = []
    for c in candidates:
        p, lag = granger_pvalue(df, target, c, maxlag)
        rows.append({"channel": c, "p_value": p, "best_lag": lag,
                     "candidate_causal_driver": p < alpha / len(candidates)})
    return pd.DataFrame(rows).sort_values("p_value", ignore_index=True)
