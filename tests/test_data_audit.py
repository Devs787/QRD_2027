"""Offline tests for the long-history data audit."""

import numpy as np
import pandas as pd

from racspt.data_audit import coverage_by_year, ticker_quality


def _cal(n=300):
    return pd.bdate_range("2000-01-03", periods=n)


def test_late_listing_is_not_counted_as_missing():
    cal = _cal()
    a = pd.Series(np.linspace(10, 20, len(cal)), index=cal)
    b = a.copy(); b.iloc[:100] = np.nan          # lists 100 days late
    q = ticker_quality(pd.DataFrame({"A": a, "B": b}), cal, 0.405, 5)
    assert q.loc["B", "first_date"] == cal[100]
    assert q.loc["B", "missing_after_listing"] == 0.0


def test_jump_and_flat_run_detected():
    cal = _cal()
    px = pd.Series(np.linspace(10, 20, len(cal)), index=cal)
    px.iloc[150:] /= 2.0                          # unadjusted 1:2 split -> log(0.5)
    px.iloc[50:57] = px.iloc[50]                  # 7 identical closes
    q = ticker_quality(px.to_frame("X"), cal, 0.405, 5)
    assert q.loc["X", "n_jumps"] == 1
    assert q.loc["X", "worst_jump_date"] == cal[150]
    assert q.loc["X", "n_flat_runs"] == 1


def test_coverage_by_year_counts_only_well_covered_tickers():
    cal = pd.bdate_range("2000-01-03", "2001-12-31")
    full = pd.Series(1.0, index=cal)
    half = full.copy(); half[half.index.year == 2000] = np.nan
    yc = coverage_by_year(pd.DataFrame({"F": full, "H": half}), cal, 0.98)
    assert yc.loc[2000] == 1 and yc.loc[2001] == 2
