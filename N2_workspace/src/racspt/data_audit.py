"""Long-history data-quality audit (exploratory; research/30y-historical-data).

Answers one question before any 30-year experiment is designed: *for each ticker, from
which date is the Yahoo price history present and believable?* It never runs a strategy
and never feeds anything back into the frozen pipeline.

All functions are pure (DataFrame in, DataFrame out) so they can be unit-tested offline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ticker_quality(
    panel: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    jump_abs_logret: float,
    flat_run_days: int,
) -> pd.DataFrame:
    """One row per ticker: first/last date, gaps after listing, jumps, flat runs.

    Returns a DataFrame (not a dict of dicts) because the result is a table that gets
    sorted, filtered and written to CSV — exactly what a DataFrame is for.

    ``calendar`` is the reference trading calendar (the index's dates). Missing days
    are counted only *after* a ticker's first price, so a late listing is reported as a
    late ``first_date``, not as millions of "missing" cells.
    """
    rows = []
    for t in panel.columns:
        s = panel[t]
        first, last = s.first_valid_index(), s.last_valid_index()
        if first is None:
            rows.append({"ticker": t, "first_date": pd.NaT, "last_date": pd.NaT,
                         "years": 0.0, "missing_after_listing": np.nan,
                         "n_jumps": 0, "worst_jump_date": pd.NaT,
                         "worst_jump_logret": np.nan, "n_flat_runs": 0,
                         "nonpositive_prices": 0})
            continue
        live_cal = calendar[(calendar >= first) & (calendar <= last)]
        live = s.reindex(live_cal)
        missing = float(live.isna().mean()) if len(live_cal) else np.nan

        px = s.loc[first:last].dropna()
        nonpos = int((px <= 0).sum())
        lr = np.log(px.where(px > 0)).diff().dropna()
        jumps = lr[lr.abs() > jump_abs_logret]
        worst = lr.abs().idxmax() if len(lr) else pd.NaT

        # Flat runs: consecutive identical closes. Group by "value changed" counter;
        # each group is one run of equal prices.
        run_id = (px != px.shift()).cumsum()
        run_len = px.groupby(run_id).size()
        n_flat = int((run_len >= flat_run_days).sum())

        rows.append({
            "ticker": t,
            "first_date": first,
            "last_date": last,
            "years": (last - first).days / 365.25,
            "missing_after_listing": missing,
            "n_jumps": int(len(jumps)),
            "worst_jump_date": worst,
            "worst_jump_logret": float(lr.loc[worst]) if len(lr) else np.nan,
            "n_flat_runs": n_flat,
            "nonpositive_prices": nonpos,
        })
    return pd.DataFrame(rows).set_index("ticker")


def coverage_by_year(
    panel: pd.DataFrame, calendar: pd.DatetimeIndex, year_coverage_min: float
) -> pd.Series:
    """How many tickers have >= ``year_coverage_min`` of each year's trading days.

    A Series indexed by year: one number per year, the natural shape for "how big is the
    usable universe if the sample started here".
    """
    p = panel.reindex(calendar)
    frac = p.notna().groupby(p.index.year).mean()   # year x ticker share present
    return (frac >= year_coverage_min).sum(axis=1).rename("n_tickers_covered")


def full_universe_start(
    quality: pd.DataFrame, min_years: float
) -> pd.DataFrame:
    """Tickers with at least ``min_years`` of history, i.e. usable for a long sample."""
    return quality[quality["years"] >= min_years]
