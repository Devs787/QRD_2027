"""Cross-market comparison: the common period must be an intersection, and restriction
must drop exactly the rows outside it, never re-time or alter the rows kept."""

import numpy as np
import pandas as pd
import pytest

from racspt.compare import common_trading_period, compare_markets, restrict_to_period


def _windows(start, end):
    return pd.DataFrame({"trade_start": [start], "trade_end": [end]})


def test_common_period_is_the_intersection():
    """Latest start, earliest end -- the 5-year India/US case in miniature."""
    s, e = common_trading_period({
        "india": _windows("2024-04-15", "2025-10-21"),
        "us": _windows("2024-04-02", "2025-10-02"),
    })
    assert s == pd.Timestamp("2024-04-15")
    assert e == pd.Timestamp("2025-10-02")


def test_non_overlapping_markets_raise():
    with pytest.raises(ValueError, match="do not overlap"):
        common_trading_period({"a": _windows("2020-01-01", "2020-06-30"),
                               "b": _windows("2021-01-01", "2021-06-30")})


def test_one_market_is_not_a_comparison():
    with pytest.raises(ValueError):
        common_trading_period({"a": _windows("2020-01-01", "2020-06-30")})


def test_restriction_is_inclusive_and_leaves_kept_rows_untouched():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    returns = pd.DataFrame({"A0_zscore": np.arange(10.0)}, index=dates)
    events = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "x": np.arange(10)})
    trades = pd.DataFrame({
        "entry_date": ["2024-01-02", "2024-01-03", "2024-01-08"],
        "exit_date":  ["2024-01-04", "2024-01-09", "2024-01-09"],
        "strategy": ["A0_zscore"] * 3,
    })
    t = restrict_to_period({"returns": returns, "events": events, "trades": trades},
                           pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-08"))
    assert list(t["returns"]["A0_zscore"]) == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    assert list(t["events"]["x"]) == [2, 3, 4, 5, 6, 7]
    # only the trade that opens AND closes inside the period survives
    assert list(t["trades"]["entry_date"]) == []  # 01-02 opens early; others close late
    t2 = restrict_to_period({"trades": trades}, pd.Timestamp("2024-01-02"),
                            pd.Timestamp("2024-01-09"))
    assert len(t2["trades"]) == 3


def test_compare_uses_only_the_common_period():
    """Returns outside the window must not move the comparison's numbers."""
    dates = pd.date_range("2024-01-01", periods=40, freq="B")
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, size=40)

    def market(tail_value):
        r = base.copy()
        r[30:] = tail_value  # wildly different returns AFTER the common end
        return {"returns": pd.DataFrame({"A0_zscore": r}, index=dates)}

    start, end = dates[0], dates[29]
    a = compare_markets({"m": market(0.5)}, start, end, ["A0_zscore"], alpha=0.1)
    b = compare_markets({"m": market(-0.5)}, start, end, ["A0_zscore"], alpha=0.1)
    pa, pb = a["performance"].iloc[0], b["performance"].iloc[0]
    assert pa["n_days"] == 30
    assert pa["sharpe"] == pytest.approx(pb["sharpe"])
