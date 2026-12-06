"""Offline tests for phases 6-9 (gate investigation, calibration, P(profit))."""

import numpy as np
import pandas as pd

from racspt import confidence_analysis as ca


def _events_forecasts(n=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", periods=n).strftime("%Y-%m-%d")
    side = np.where(rng.random(n) < 0.5, "LONG_SPREAD", "SHORT_SPREAD")
    y_hat = rng.normal(0, 0.01, n)
    ev = pd.DataFrame({
        "strategy": "S", "gate_ruled": True, "date": dates, "pair": "A-B", "side": side,
        "z": np.where(side == "LONG_SPREAD", -2.2, 2.2), "y_hat": y_hat,
        "lower": y_hat - 0.05, "upper": y_hat + 0.05,
        "gate_lower": y_hat - 0.01, "gate_upper": y_hat + 0.01, "cost_buffer": 0.002,
        "regime": "bull", "accepted": rng.random(n) < 0.1, "window": 0,
        "counterfactual_net_return": rng.normal(0, 0.01, n)})
    fc = pd.DataFrame({"date": dates, "pair": "A-B", "mode": "aci", "alpha_t": 0.1,
                       "q": 0.05, "q_gate": 0.01, "target": rng.normal(0, 0.03, n),
                       "spread_volatility": 0.01, "y_hat": y_hat,
                       "lower": y_hat - 0.05, "upper": y_hat + 0.05, "covered": True})
    return ev, fc


def test_margin_sign_follows_trade_direction():
    ev, fc = _events_forecasts()
    sig = ca.signal_table(ev, fc, "S", "aci")
    long_ = sig[sig["side"] == "LONG_SPREAD"].iloc[0]
    short = sig[sig["side"] == "SHORT_SPREAD"].iloc[0]
    assert np.isclose(long_["margin"], long_["gate_lower"] - 0.002)
    assert np.isclose(short["margin"], -short["gate_upper"] - 0.002)


def test_pop_training_rows_are_embargoed():
    ev, fc = _events_forecasts(n=600)
    sig = ca.signal_table(ev, fc, "S", "aci")
    d = sig["date"]
    win = pd.DataFrame({"window": [1], "trade_start": [d.iloc[500]],
                        "trade_end": [d.iloc[-1]]})
    pred = ca.walk_forward_pop(sig, win, embargo_bdays=7, min_train=100, C=1.0,
                               seed=0, calibrations=["none"], cv_splits=3)
    # training rows: dated strictly before trade_start - 7 bdays -> 493 rows
    assert pred["n_train"].iloc[0] == 493
    assert pred["date"].min() >= d.iloc[500]


def test_noise_model_does_not_beat_base_rate_by_much():
    ev, fc = _events_forecasts(n=1500, seed=1)
    sig = ca.signal_table(ev, fc, "S", "aci")
    d = sig["date"]
    win = pd.DataFrame({"window": [1], "trade_start": [d.iloc[1000]],
                        "trade_end": [d.iloc[-1]]})
    pred = ca.walk_forward_pop(sig, win, 7, 300, 1.0, 0, ["none"], 3)
    s = ca.pop_scores(pred, ["p_none"], 5, 0.5)["scores"].set_index("model")
    assert s.loc["p_none", "brier"] > s.loc["base_rate", "brier"] - 0.01


def test_interval_scaling_hits_coverage_at_k1():
    _, fc = _events_forecasts()
    fc["covered"] = (fc["target"] - fc["y_hat"]).abs() <= 0.05
    r = ca.interval_reliability(fc, "aci", 5, [1.0])
    assert np.isclose(r["scaled"]["coverage"].iloc[0], fc["covered"].mean())
