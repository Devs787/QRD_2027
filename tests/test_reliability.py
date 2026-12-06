"""Offline tests for phases 10-16 (racspt.reliability)."""

import numpy as np
import pandas as pd

from racspt import reliability as rl


def test_forecast_skill_perfect_and_zero():
    y = np.array([0.01, -0.02, 0.03, -0.01])
    fc = pd.DataFrame({"mode": "aci", "target": y, "y_hat": y})
    s = rl.forecast_skill(fc)
    assert np.isclose(s["oos_r2_vs_zero"], 1.0) and s["hit_rate"] == 1.0
    s0 = rl.forecast_skill(fc.assign(y_hat=0.0))
    assert np.isclose(s0["oos_r2_vs_zero"], 0.0) and s0["share_yhat_zero"] == 1.0


def test_decide_requires_all_three_conditions():
    pred = pd.DataFrame({
        "side": ["LONG_SPREAD", "SHORT_SPREAD", "LONG_SPREAD", "LONG_SPREAD"],
        "p_primary": [0.6, 0.6, 0.4, 0.6], "e_ret": [0.001, 0.001, 0.001, -0.001],
        "signed_yhat": [0.0, 0.01, 0.01, 0.01]})
    d = rl.decide(pred, 0.5, 0.0)["decision"].tolist()
    assert d == ["BUY_SPREAD", "SELL_SPREAD", "NO_TRADE", "NO_TRADE"]


def _sig(n=900, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    sig = pd.DataFrame({f: rng.normal(size=n) for f in rl.FEATURES})
    sig["abs_z"] = x                                       # one informative feature
    sig["win"] = (x + rng.normal(scale=0.5, size=n)) > 0
    sig["counterfactual_net_return"] = np.where(sig["win"], 0.01, -0.01)
    sig["date"] = pd.bdate_range("2000-01-03", periods=n)
    for c, v in {"pair": "A-B", "side": "LONG_SPREAD", "window": 1, "accepted": False,
                 "signed_yhat": 0.0}.items():
        sig[c] = v
    return sig


CFG = {"min_train": 200, "val_frac": 0.3, "cv_splits": 3, "fallback_model": "lr_sigmoid",
       "models": {"lr": {"C": 1.0}, "rf": {"n_estimators": 20, "max_depth": 3,
                                          "min_samples_leaf": 10},
                  "hgb": {"max_iter": 20, "max_depth": 2, "min_samples_leaf": 10}},
       "regressor": {"max_iter": 20, "max_depth": 2, "min_samples_leaf": 10}}


def test_profit_walk_forward_is_embargoed_and_learns_signal():
    sig = _sig()
    d = sig["date"]
    win = pd.DataFrame({"window": [1], "trade_start": [d.iloc[600]],
                        "trade_end": [d.iloc[-1]]})
    pred = rl.walk_forward_profit(sig, win, 7, CFG, seed=0)
    assert pred["n_train"].iloc[0] == 593            # dated < start - 7 bdays
    assert pred["date"].min() >= d.iloc[600]
    sc = rl.profit_scores(pred, 5).set_index("model")
    assert sc.loc["p_primary", "bss"] > 0.2          # real signal is found
    assert sc.loc["p_primary", "win_top_q"] > sc.loc["p_primary", "win_bottom_q"]


def test_train_years_limits_history():
    sig = _sig(n=900)
    d = sig["date"]
    win = pd.DataFrame({"window": [1], "trade_start": [d.iloc[800]],
                        "trade_end": [d.iloc[-1]]})
    full = rl.walk_forward_profit(sig, win, 7, CFG, seed=0)
    short = rl.walk_forward_profit(sig, win, 7, {**CFG, "train_years": 1}, seed=0)
    assert full["n_train"].iloc[0] == 793
    assert short["n_train"].iloc[0] < 300            # ~1 year of business days
    assert len(full) == len(short)                   # same test signals


def test_past_regime_coverage_uses_only_matured_forecasts():
    dates = pd.bdate_range("2001-01-01", periods=10)
    fc = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "mode": "regime_aci",
                       "regime": "bull", "target": 0.0,
                       "covered": [True, False] + [True] * 8})
    sig = pd.DataFrame({"date": [dates[2], dates[4], dates[4]],
                        "regime": ["bull", "bull", "bear"]})
    c = rl.past_regime_coverage(fc, sig, "regime_aci", horizon=2)
    # forecast of day 0 matures on day 2: NOT strictly before a day-2 signal
    assert c["regime_past_n"].tolist() == [0, 2, 0]
    assert np.isnan(c["regime_past_coverage"].iloc[0])
    assert c["regime_past_coverage"].iloc[1] == 0.5
    assert np.isnan(c["regime_past_coverage"].iloc[2])


def test_decide_vs_base_uses_training_base_rate():
    pred = pd.DataFrame({"side": ["LONG_SPREAD", "SHORT_SPREAD"], "p_primary": [0.3, 0.3],
                         "base_rate": [0.25, 0.35], "e_ret": [0.001, 0.001],
                         "signed_yhat": [0.0, 0.0]})
    assert rl.decide_vs_base(pred, 0.0)["decision"].tolist() == ["BUY_SPREAD", "NO_TRADE"]
