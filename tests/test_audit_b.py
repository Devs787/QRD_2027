"""The Addendum B audit must catch the problems it claims to check for."""

import numpy as np
import pandas as pd

from racspt import audit_b as au


def _setup(days_held):
    cal = pd.bdate_range("2001-01-01", periods=60)
    ev = pd.DataFrame({"strategy": "S", "gate_ruled": True, "date": cal[:40],
                       "pair": "A-B", "counterfactual_net_return": 0.01,
                       "counterfactual_days": days_held})
    win = pd.DataFrame({"window": [1], "trade_start": [cal[40]]})
    pred = pd.DataFrame({"window": [1], "date": [cal[45]], "n_train": [30]})
    return cal, ev, win, pred


def test_exit_dates_add_held_trading_days():
    cal = pd.bdate_range("2001-01-01", periods=10)
    e = au.exit_dates(pd.Series([cal[2]]), pd.Series([3]), cal)
    assert e.iloc[0] == cal[5]


def test_embargo_passes_when_trades_closed():
    cal, ev, win, pred = _setup(days_held=2)
    rows = au.audit_embargo(pred, ev, win, "S", embargo_bdays=7, cal=cal)
    assert all(r["ok"] for r in rows)


def test_embargo_catches_leak():
    # trades held 20 days: some training outcomes are only known AFTER trade_start
    cal, ev, win, pred = _setup(days_held=20)
    rows = au.audit_embargo(pred, ev, win, "S", embargo_bdays=7, cal=cal)
    assert not rows[0]["ok"]


def test_decision_audit_catches_wrong_decision():
    pred = pd.DataFrame({"p_primary": [0.6], "base_rate": [0.5], "e_ret": [0.01],
                         "signed_yhat": [0.0], "side": ["LONG_SPREAD"],
                         "decision": ["SELL_SPREAD"]})
    assert not au.audit_decisions(pred)[0]["ok"]
    pred["decision"] = "BUY_SPREAD"
    assert au.audit_decisions(pred)[0]["ok"]


def test_regime_confidence_audit_catches_future_leak():
    d = pd.bdate_range("2001-01-01", periods=10)
    fc = pd.DataFrame({"date": d, "pair": "A-B", "mode": "regime_aci", "y_hat": 0.0,
                       "lower": -1.0, "upper": 1.0, "alpha_t": 0.1, "regime": "bull",
                       "target": 0.0, "covered": [True] * 5 + [False] * 5})
    ev = pd.DataFrame({"strategy": "S", "gate_ruled": True, "date": [d[6]],
                       "pair": "A-B", "regime": "bull"})
    good = pd.DataFrame({"date": [d[6]], "pair": "A-B", "y_hat": 0.0, "lower": -1.0,
                         "upper": 1.0, "alpha_t": 0.1, "regime": "bull",
                         "regime_past_coverage": [1.0], "regime_past_n": [4]})
    ok = au.audit_regime_confidence(good, fc, ev, "S", horizon=2, sample=10, seed=0)
    assert all(r["ok"] for r in ok)
    leaky = good.assign(regime_past_coverage=[5 / 7], regime_past_n=[7])  # used d[6..]
    bad = au.audit_regime_confidence(leaky, fc, ev, "S", horizon=2, sample=10, seed=0)
    assert not all(r["ok"] for r in bad)
