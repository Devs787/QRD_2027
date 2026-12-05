"""Data layer: cleaning rules, checksums, cache round-trip.

The important test here is `test_never_backfills`: forward-filling carries the last
*known* price forward (information available at the time), while back-filling would copy
a *future* price backwards, which is look-ahead and is forbidden outright (spec 6.5).
"""

import numpy as np
import pandas as pd
import pytest

from racspt.data import (
    clean_panel,
    load_panel,
    log_returns,
    realised_vol,
    save_panel,
    sha256_file,
)


def _panel(n=50, cols=("A", "B", "C")):
    idx = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(0)
    data = {c: 100.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))) for c in cols}
    return pd.DataFrame(data, index=idx)


def test_cache_roundtrip_and_hash_is_stable(tmp_path):
    df = _panel()
    p = tmp_path / "x.csv"
    h1 = save_panel(df, p)
    back = load_panel(p)
    # 10 dp in the CSV, so compare to that tolerance rather than exactly.
    pd.testing.assert_index_equal(back.index, df.index, check_names=False)
    assert np.allclose(back.values, df.values, atol=1e-9)
    h2 = save_panel(back, p)
    assert h1 == h2 == sha256_file(p), "writing identical data must give an identical hash"


def test_never_backfills():
    """A leading NaN must be dropped, never filled from the future."""
    df = _panel(20)
    df.iloc[0:3, 0] = np.nan              # A has no price for the first 3 days
    first_real = df["A"].iloc[3]
    clean, _ = clean_panel(df, max_missing_frac=0.5, ffill_limit=3)
    assert len(clean) == 17, "the 3 leading NaN rows should be dropped"
    assert clean["A"].iloc[0] == pytest.approx(first_real)
    assert clean.index[0] == df.index[3]


def test_ffill_respects_the_three_day_limit():
    df = _panel(40)
    df.iloc[10:13, 1] = np.nan            # a 3-day gap: fillable
    df.iloc[20:25, 1] = np.nan            # a 5-day gap: not fillable
    clean, rep = clean_panel(df, max_missing_frac=0.5, ffill_limit=3)
    # Only the 3-day gap is filled. The 5-day gap is left entirely alone (not
    # half-filled, which is what a bare ffill(limit=3) would do) and its rows drop.
    assert rep.filled_cells == 3
    assert len(clean) == 35               # the 5 unfillable rows are dropped
    assert clean.isna().sum().sum() == 0


def test_sparse_ticker_dropped_with_a_reason():
    df = _panel(100)
    df.iloc[:40, 2] = np.nan              # C missing 40% of days
    clean, rep = clean_panel(df, max_missing_frac=0.02, ffill_limit=3)
    assert "C" not in clean.columns
    assert "C" in rep.dropped and "missing" in rep.dropped["C"]
    assert rep.n_tickers_in == 3 and rep.n_tickers_out == 2


def test_non_positive_prices_dropped():
    df = _panel(30)
    df.iloc[5, 0] = 0.0                   # log price undefined
    clean, rep = clean_panel(df)
    assert "A" not in clean.columns
    assert "non-positive" in rep.dropped["A"]


def test_log_returns_are_additive():
    df = _panel(30)
    r = log_returns(df)
    assert r.iloc[0].isna().all()         # first row undefined by construction
    total = np.log(df["A"].iloc[-1] / df["A"].iloc[0])
    assert r["A"].iloc[1:].sum() == pytest.approx(total)


def test_realised_vol_has_no_short_window_values():
    r = log_returns(_panel(60))["A"]
    v = realised_vol(r, window=20)
    assert v.iloc[:20].isna().all(), "min_periods must suppress partial windows"
    assert np.isfinite(v.iloc[25])
    ann = realised_vol(r, window=20, annualise=True)
    assert ann.iloc[25] == pytest.approx(v.iloc[25] * np.sqrt(252.0))


def test_cached_market_data_matches_configs():
    """The real cached panels exist, cover the span and contain no NaNs after cleaning."""
    from pathlib import Path

    from racspt.config import load_config

    for name in ("india", "us"):
        cfg = load_config(f"configs/{name}.yaml")
        if not Path(cfg.data.cache).exists():
            pytest.skip(f"{cfg.data.cache} not downloaded yet")
        panel = load_panel(cfg.data.cache)
        clean, rep = clean_panel(panel, cfg.data.max_missing_frac, cfg.data.ffill_limit)
        assert clean.isna().sum().sum() == 0
        assert len(clean) > 3000, "expect ~13 years of daily data"
        assert str(panel.index[0].date()) >= cfg.data.start


# --------------------------------------------------------------------- single loader


def test_trim_to_common_calendar_removes_the_leading_index_gap():
    """India's panel starts one day before ^NSEI's first print; that day must go.

    Left in, the single NaN would propagate into mkt_return_5 and mkt_vol_20 for the
    first 20 rows, and those rows would then be dropped by the feature builder at a
    different position for every pair -- so formation windows would stop lining up
    across pairs.
    """
    from racspt.data import trim_to_common_calendar

    idx = pd.bdate_range("2020-01-01", periods=40)
    panel = pd.DataFrame({"A": np.arange(40.0) + 100}, index=idx)
    index = pd.Series(np.arange(38.0) + 1000, index=idx[1:39], name="^X")

    panel_t, index_t = trim_to_common_calendar(panel, index)
    assert panel_t.index[0] == idx[1], "the leading uncovered day was not trimmed"
    assert panel_t.index[-1] == idx[38], "the trailing uncovered day was not trimmed"
    assert index_t.index.equals(panel_t.index)
    assert index_t.isna().sum() == 0


def test_trim_keeps_interior_gaps_forward_filled():
    """An interior missing index day is forward-filled, not trimmed away."""
    from racspt.data import trim_to_common_calendar

    idx = pd.bdate_range("2020-01-01", periods=20)
    panel = pd.DataFrame({"A": np.arange(20.0) + 100}, index=idx)
    keep = idx.delete(10)                       # the index simply has no print that day
    index = pd.Series(np.arange(19.0) + 1000, index=keep, name="^X")

    panel_t, index_t = trim_to_common_calendar(panel, index)
    assert len(panel_t) == 20, "an interior gap must not shorten the panel"
    assert index_t.loc[idx[10]] == index_t.loc[idx[9]], "interior gap not forward-filled"


def test_load_market_is_consistent_across_calls():
    """The single entry point must give every milestone identical data."""
    from pathlib import Path

    from racspt.config import load_config
    from racspt.data import load_market

    for name in ("india", "us"):
        cfg = load_config(f"configs/{name}.yaml")
        if not Path(cfg.data.cache).exists():
            pytest.skip(f"{name} not downloaded")
        a, b = load_market(cfg), load_market(cfg)
        pd.testing.assert_frame_equal(a.panel, b.panel)
        pd.testing.assert_series_equal(a.index, b.index)
        assert a.panel_sha == b.panel_sha
        # The invariants every later milestone relies on:
        assert a.panel.isna().sum().sum() == 0
        assert a.index.isna().sum() == 0
        assert a.index.index.equals(a.panel.index)
        assert a.panel.index.is_monotonic_increasing
        assert a.panel.index.is_unique
