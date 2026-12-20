"""Data preparation for the 30-year research figures (scripts/make_30y_figures.py).

Every function here turns a results CSV into the exact table a figure plots. Nothing is
typed in by hand, and each table is also written next to its PNG so that
tests/test_figures_30y.py can recompute it from the source CSVs and compare.

Pure functions (DataFrame in, DataFrame out): plotting lives in the script, so the numbers
can be tested without rendering anything.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

MODE_LABEL = {"split": "C1 split", "aci": "C2 ACI", "regime_aci": "C3 Regime-ACI"}


def coverage_by_year(fc: pd.DataFrame) -> pd.DataFrame:
    """Matured-forecast coverage per calendar year and conformal mode (year x mode)."""
    m = fc[fc["target"].notna()].copy()
    m["year"] = pd.to_datetime(m["date"]).dt.year
    t = m.groupby(["year", "mode"])["covered"].mean().unstack("mode")
    return t[[c for c in MODE_LABEL if c in t.columns]]


def regime_coverage(coverage: pd.DataFrame, variant: str = "C3_regime_aci") -> pd.DataFrame:
    """Per-regime rows of run_walkforward's coverage.csv for one variant."""
    c = coverage[(coverage["variant"] == variant)
                 & coverage["slice"].str.startswith("regime:")].copy()
    c["regime"] = c["slice"].str.replace("regime:", "", regex=False)
    return c.set_index("regime")[["n", "picp", "mpiw"]].reindex(["bull", "sideways", "bear"])


def calibration_bins(pred: pd.DataFrame, p_col: str, y_col: str, n_bins: int) -> pd.DataFrame:
    """Equal-count bins of predicted probability: mean P vs realised rate.

    Equal-count (quantile) bins, not equal-width: almost all predictions sit in a narrow
    band near the base rate, so equal-width bins would leave most bins empty and put
    the whole sample in one or two points.
    """
    p = pred[p_col].to_numpy(float)
    y = pred[y_col].astype(float).to_numpy()
    b = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False).to_numpy()
    df = pd.DataFrame({"bin": b, "p": p, "y": y})
    out = df.groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"),
                                realised=("y", "mean"))
    # Wilson-free normal SE of a proportion: enough to show which gaps are noise.
    out["se"] = np.sqrt(out["realised"] * (1 - out["realised"]) / out["n"])
    return out.reset_index()


def equity_curves(returns: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Cumulative net return, compounded: prod(1 + r) - 1 (returns are already net)."""
    r = returns[list(cols)].fillna(0.0)
    return (1.0 + r).cumprod() - 1.0


def verdict_lookup(verdict: pd.DataFrame, hypothesis_prefix: str, run: str) -> pd.Series:
    """The single verdict row for (hypothesis, run); raises if absent or ambiguous."""
    v = verdict[verdict["hypothesis"].str.startswith(hypothesis_prefix)
                & (verdict["run"] == run)]
    if len(v) != 1:
        raise KeyError(f"{len(v)} verdict rows for {hypothesis_prefix!r} / {run!r}")
    return v.iloc[0]
