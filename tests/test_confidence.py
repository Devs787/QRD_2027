"""Offline tests for the confidence summaries."""

import numpy as np
import pandas as pd

from racspt import confidence as cf


def _fc():
    d = pd.bdate_range("2000-01-03", periods=10).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "date": list(d) * 2, "mode": ["aci"] * 10 + ["split"] * 10,
        "pair": ["A-B"] * 20, "y_hat": 0.0, "lower": -1.0, "upper": 1.0,
        "alpha_t": 0.1, "regime": "bull",
        "target": [0.5] * 9 + [np.nan] + [2.0] * 10,
        "covered": [True] * 9 + [False] + [False] * 10,
    })


def test_unmatured_forecasts_are_not_scored():
    per = cf.coverage_by_period(_fc(), {"all": ["2000-01-01", "2000-12-31"]}, 0.1)
    aci = per[per["mode"] == "aci"].iloc[0]
    assert aci["n"] == 9 and aci["coverage"] == 1.0
    assert per[per["mode"] == "split"].iloc[0]["coverage"] == 0.0


def test_latest_interval_is_last_date_per_pair():
    lat = cf.latest_intervals(_fc(), "aci")
    assert len(lat) == 1 and lat.loc[0, "date"] == pd.Timestamp("2000-01-14")
    assert not lat.loc[0, "interval_excludes_zero"]


def test_selection_value_compares_accepted_and_rejected():
    ev = pd.DataFrame({"strategy": "S", "gate_ruled": True,
                       "accepted": [True, True, False, False],
                       "counterfactual_net_return": [0.02, 0.0, -0.01, -0.03]})
    s = cf.selection_value(ev, "S")
    assert s["n_accepted"] == 2 and np.isclose(s["difference"], 0.03)
