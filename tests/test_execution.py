"""Step 5: explicit execution costs and delay (racspt.execution).

The anchor test: with delay 0, no borrow, and a per-side cost equal to the frozen c_leg,
the explicit model must reproduce the frozen backtest exactly. Every other test changes
ONE component and checks that exactly that component moves the result.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from racspt import execution as ex
from racspt.backtest import _counterfactual_return, backtest_pair
from racspt.config import load_config
from racspt.strategy import STRATEGIES, hedge_weights

BETA = 0.8


def _cfg(**exe):
    cfg = load_config("configs/synthetic.yaml")
    return dataclasses.replace(cfg, execution=dataclasses.replace(cfg.execution, **exe))


def _frozen_equivalent(cfg):
    """Explicit model configured to mean exactly what the frozen code charges."""
    return dataclasses.replace(cfg, execution=dataclasses.replace(
        cfg.execution, enabled=True, delay_days=0, commission_bp=cfg.trade.c_leg * 1e4,
        half_spread_bp=0.0, slippage_bp=0.0, borrow_fee_annual=0.0))


def _data(seed=0, n=120):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n)
    z = np.cumsum(rng.normal(0, 0.6, n))
    z = 3.0 * np.tanh(z / 3.0)            # wanders across +-2 several times
    fc = pd.DataFrame({"zscore": z, "y_hat": 0.0, "lower": -0.05, "upper": 0.05,
                       "gate_lower": -0.05, "gate_upper": 0.05,
                       "spread_volatility": 0.01, "regime": "bull"}, index=dates)
    ra = pd.Series(rng.normal(0, 0.01, n), index=dates)
    rb = pd.Series(rng.normal(0, 0.01, n), index=dates)
    return fc, ra, rb


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_explicit_model_reproduces_frozen_backtest(seed):
    cfg = load_config("configs/synthetic.yaml")
    fc, ra, rb = _data(seed)
    spec = STRATEGIES["A0_zscore"]
    a = backtest_pair(fc, ra, rb, BETA, spec, cfg)
    b = backtest_pair(fc, ra, rb, BETA, spec, _frozen_equivalent(cfg))
    assert len(a.trades) > 0
    assert np.allclose(a.daily_returns.to_numpy(), b.daily_returns.to_numpy(), atol=1e-15)
    assert np.allclose(a.trades["net_return"], b.trades["net_return"])
    assert (a.events["counterfactual_exit"] == b.events["counterfactual_exit"]).all()
    assert np.allclose(a.events["counterfactual_net_return"],
                       b.events["counterfactual_net_return"])
    assert (a.events["counterfactual_days"] == b.events["counterfactual_days"]).all()


def test_c_leg_and_c_slip_are_ignored_when_enabled():
    """No double counting: the frozen lump-sum costs must not leak into the explicit model."""
    cfg = _cfg(enabled=True)
    fc, ra, rb = _data()
    spec = STRATEGIES["A0_zscore"]
    a = backtest_pair(fc, ra, rb, BETA, spec, cfg)
    big = dataclasses.replace(cfg, trade=dataclasses.replace(cfg.trade, c_leg=0.5, c_slip=0.5))
    b = backtest_pair(fc, ra, rb, BETA, spec, big)
    assert np.allclose(a.daily_returns, b.daily_returns)


@pytest.mark.parametrize("component", ["commission_bp", "half_spread_bp", "slippage_bp"])
def test_each_trading_component_charged_twice_per_trade(component):
    base = _cfg(enabled=True, delay_days=1, commission_bp=0.0, half_spread_bp=0.0,
                slippage_bp=0.0, borrow_fee_annual=0.0)
    bumped = dataclasses.replace(base, execution=dataclasses.replace(
        base.execution, **{component: 3.0}))
    fc, ra, rb = _data()
    spec = STRATEGIES["A0_zscore"]
    a = backtest_pair(fc, ra, rb, BETA, spec, base)
    b = backtest_pair(fc, ra, rb, BETA, spec, bumped)
    # 3 bp per side, entry + exit, on gross weight w (=1 for A0)
    expect = 2 * 3e-4 * a.trades["weight"]
    assert np.allclose(a.trades["net_return"] - b.trades["net_return"], expect)
    assert np.isclose(a.daily_returns.sum() - b.daily_returns.sum(), expect.sum())
    assert np.allclose(b.trades["cost_trading"], expect)


def test_borrow_fee_on_short_leg_per_day_held():
    cfg = _cfg(enabled=True, delay_days=1, commission_bp=0.0, half_spread_bp=0.0,
               slippage_bp=0.0, borrow_fee_annual=0.0)
    fee = dataclasses.replace(cfg, execution=dataclasses.replace(cfg.execution,
                                                                 borrow_fee_annual=0.0252))
    fc, ra, rb = _data()
    spec = STRATEGIES["A0_zscore"]
    a = backtest_pair(fc, ra, rb, BETA, spec, cfg)
    b = backtest_pair(fc, ra, rb, BETA, spec, fee)
    w_a, w_b = hedge_weights(BETA)
    side = np.where(b.trades["side"] == "LONG_SPREAD", 1, -1)
    short = np.array([ex.short_notional(s, w_a, w_b) for s in side])
    expect = b.trades["weight"] * short * 0.0252 / 252 * b.trades["holding_days"]
    assert np.allclose(a.trades["net_return"] - b.trades["net_return"], expect)
    assert np.allclose(b.trades["cost_borrow"], expect)


def test_short_notional_by_side():
    w_a, w_b = hedge_weights(0.8)            # long a, short b when LONG_SPREAD
    assert np.isclose(ex.short_notional(1, w_a, w_b), abs(w_b))
    assert np.isclose(ex.short_notional(-1, w_a, w_b), w_a)


def test_one_day_delay_shifts_entry_and_first_return():
    cfg = _cfg(enabled=True, delay_days=1)
    fc, ra, rb = _data()
    r = backtest_pair(fc, ra, rb, BETA, STRATEGIES["A0_zscore"], cfg)
    acc = r.events[r.events["accepted"]]
    tr = r.trades
    cal = fc.index
    # each trade fills one close after the decision that opened it
    for _, t in tr.iterrows():
        assert cal.get_loc(t["entry_date"]) == cal.get_loc(t["decision_date"]) + 1
    assert set(tr["decision_date"]) <= set(acc["date"])


@pytest.mark.parametrize("delay", [1, 2, 3])
def test_every_fill_is_exactly_delay_closes_after_decision(delay):
    """Regression (2026-12-07): with delay >= 2 a late signal was clipped onto the last
    day and closed at once, charging a round trip with no exposure."""
    cfg = _cfg(enabled=True, delay_days=delay)
    fc, ra, rb = _data(0)
    n = len(fc)
    for k in range(1, delay + 2):            # a fresh crossing k days before the window end
        f = fc.copy()
        f["zscore"] = 0.0
        f.iloc[n - k - 1:, f.columns.get_loc("zscore")] = -3.0
        tr = backtest_pair(f, ra, rb, BETA, STRATEGIES["A0_zscore"], cfg).trades
        cal = f.index
        for _, t in tr.iterrows():
            assert cal.get_loc(t["entry_date"]) == cal.get_loc(t["decision_date"]) + delay
        # a fill that would land beyond the window must not become a trade
        assert len(tr) == (1 if k > delay else 0)


def test_counterfactual_delay_zero_matches_frozen():
    cfg = load_config("configs/synthetic.yaml")
    fc, ra, rb = _data()
    z = fc["zscore"].to_numpy()
    w_a, w_b = hedge_weights(BETA)
    eq = _frozen_equivalent(cfg)
    for start in range(0, 100, 7):
        f = _counterfactual_return(1, start, ra.to_numpy(), rb.to_numpy(), z, w_a, w_b, cfg)
        e = ex.counterfactual_exec(1, start, ra.to_numpy(), rb.to_numpy(), z, w_a, w_b, eq)
        assert np.isclose(f[0], e[0]) and f[1] == e[1] and f[2] == e[2]


def test_cost_buffer_exec_round_trip():
    cfg = _cfg(enabled=True, commission_bp=1, half_spread_bp=2, slippage_bp=1,
               borrow_fee_annual=0.0)
    assert np.isclose(ex.cost_buffer_exec(cfg, 0.5), 2 * 4e-4 * 1.5)
