"""Offline tests for the US long-history validation."""

import numpy as np
import pandas as pd

from racspt import us_validation as uv


def _m():
    return pd.DataFrame({
        "ticker": ["OLD", "RECY", "GONE", "LIVE", "AAL", "AAL"],
        "start_date": pd.to_datetime(["1990-01-01", "1990-01-01", "1990-01-01",
                                      "1990-01-01", "1996-01-02", "2015-03-23"]),
        "end_date": pd.to_datetime(["2000-06-30", "1999-12-31", "1998-01-01", None,
                                    "1997-01-15", None]),
    })


def test_departed_excludes_current_members_even_with_old_spell():
    d = uv.departed_members(_m(), pd.Timestamp("1996-01-02"))
    assert set(d["ticker"]) == {"OLD", "RECY", "GONE"}   # AAL is a member today


def test_coverage_verdicts():
    d = uv.departed_members(_m(), pd.Timestamp("1996-01-02"))
    idx = pd.bdate_range("1996-01-02", "2010-12-31")
    panel = pd.DataFrame(index=idx, dtype=float)
    panel["OLD"] = 1.0                                  # full history
    panel["RECY"] = np.where(idx >= "2005-01-03", 1.0, np.nan)  # new company
    cov = uv.classify_coverage(d, panel, 0.9).set_index("ticker")["verdict"]
    assert cov["OLD"] == "covered"
    assert cov["RECY"] == "recycled"
    assert cov["GONE"] == "no_data"


def test_member_at_start_uses_spells():
    um = uv.universe_membership(_m(), ["AAL", "LIVE", "ZZZ"], pd.Timestamp("1996-01-02"))
    assert um.loc["AAL", "member_at_start"] and um.loc["LIVE", "member_at_start"]
    assert not um.loc["ZZZ", "in_membership_file"]


def test_jump_next_to_split_is_suspect_and_tz_aware_splits_ok():
    idx = pd.bdate_range("2016-06-01", periods=40)
    px = pd.Series(100.0, index=idx); px.iloc[20:] = 160.0
    flat = pd.Series(100.0, index=idx)
    sp = pd.Series([1.319], index=pd.DatetimeIndex([idx[20]]).tz_localize("America/New_York"))
    empty_aware = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="America/New_York"))
    jm = uv.classify_jumps(pd.DataFrame({"X": px, "Y": px}), flat,
                           {"X": sp, "Y": empty_aware}, 0.405, 3).set_index("ticker")
    assert jm.loc["X", "verdict"] == "suspect_adjustment"
    assert jm.loc["Y", "verdict"] == "likely_genuine"


def test_overlap_ignores_constant_adjustment_factor():
    idx = pd.bdate_range("2020-01-01", periods=50)
    a = pd.DataFrame({"T": np.linspace(10, 20, 50)}, index=idx)
    ov = uv.overlap_consistency(a * 0.97, a, 1e-4)
    assert ov.loc["T", "n_mismatch"] == 0
