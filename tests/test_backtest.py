"""M4 acceptance tests (spec Section 10, M4) -- the highest bug-risk milestone.

The six the spec requires:
  1. a hand-built z and interval sequence gives the expected accept/abstain decisions,
     **long only when L > C and z <= -z_entry**;
  2. cost timing: costs are charged on the entry and exit closes, and returns start t+1;
  3. a trade whose ds exactly equals the buffer nets ~ 0;
  4. stop-loss blocks re-entry until |z| < z_entry;
  5. the no-look-ahead price-perturbation test;
  6. one trade's P&L checked by hand (worked through in the docstring).
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from racspt.backtest import backtest_pair, portfolio_returns
from racspt.config import load_config
from racspt.strategy import (
    FLAT,
    LONG,
    SHORT,
    STRATEGIES,
    cost_buffer,
    decide_side,
    decide_weight,
    hedge_weights,
    normalised_uncertainty,
    position_weight,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/india.yaml")


def _frame(z, y_hat=None, lower=None, upper=None, sig=0.01, regime=None, n=None):
    """Build a per-day forecast frame by hand, so decisions can be reasoned about."""
    n = len(z) if n is None else n
    idx = pd.bdate_range("2020-01-01", periods=n)
    zeros = np.zeros(n)
    return pd.DataFrame({
        "zscore": np.asarray(z, dtype="float64"),
        "y_hat": zeros if y_hat is None else np.asarray(y_hat, dtype="float64"),
        "lower": zeros if lower is None else np.asarray(lower, dtype="float64"),
        "upper": zeros if upper is None else np.asarray(upper, dtype="float64"),
        "spread_volatility": np.full(n, sig),
        "regime": np.full(n, regime, dtype=object),
    }, index=idx)


# --------------------------------------------------------------------------- test 1


def test_gate_directions_on_a_hand_built_sequence(cfg):
    """LONG only when z <= -z_entry AND L > C; SHORT only when z >= z_entry AND U < -C."""
    C = 0.004
    a3 = STRATEGIES["A3_cp_aci"]
    ze = cfg.trade.z_entry        # 2.0

    # --- the four cases that must open a position or refuse ---------------------
    # z stretched low (wants long), interval entirely above the buffer -> LONG
    assert decide_side(a3, z=-2.5, cost=C, lower=0.01, upper=0.02, z_entry=ze) == LONG
    # same z, but the interval straddles the buffer -> abstain
    assert decide_side(a3, z=-2.5, cost=C, lower=0.001, upper=0.02, z_entry=ze) == FLAT
    # z stretched high (wants short), interval entirely below -C -> SHORT
    assert decide_side(a3, z=2.5, cost=C, lower=-0.02, upper=-0.01, z_entry=ze) == SHORT
    # same z, interval not low enough -> abstain
    assert decide_side(a3, z=2.5, cost=C, lower=-0.02, upper=-0.001, z_entry=ze) == FLAT

    # --- z alone is never enough for a gated strategy ---------------------------
    assert decide_side(a3, z=-1.9, cost=C, lower=0.01, upper=0.02, z_entry=ze) == FLAT

    # --- the sign error the draft paper contains -------------------------------
    # eq. 16 as drafted pairs a LONG with U < -C. That combination must NOT trade:
    # a spread stretched low whose interval says it will fall further is the worst
    # possible long.
    assert decide_side(a3, z=-2.5, cost=C, lower=-0.02, upper=-0.01, z_entry=ze) == FLAT

    # --- exactly at the buffer is not "clear of" it (strict inequality) ---------
    assert decide_side(a3, z=-2.5, cost=C, lower=C, upper=0.02, z_entry=ze) == FLAT
    assert decide_side(a3, z=-2.5, cost=C, lower=C + 1e-9, upper=0.02, z_entry=ze) == LONG


def test_each_rung_gates_as_specified(cfg):
    C, ze = 0.004, cfg.trade.z_entry
    z, lo, hi, yh = -2.5, 0.001, 0.02, 0.01     # point clears C, interval does not

    # A0 ignores the forecast entirely.
    assert decide_side(STRATEGIES["A0_zscore"], z=z, cost=C, z_entry=ze) == LONG
    # A1 uses the point forecast only: 0.01 > 0.004 -> trade.
    assert decide_side(STRATEGIES["A1_ml_point"], z=z, cost=C, y_hat=yh, z_entry=ze) == LONG
    # A1 refuses when the point forecast does not clear the buffer.
    assert decide_side(STRATEGIES["A1_ml_point"], z=z, cost=C, y_hat=0.001, z_entry=ze) == FLAT
    # A2/A3 use the whole interval: L = 0.001 < C -> abstain even though y_hat clears.
    for key in ("A2_cp_split", "A3_cp_aci", "A5_racspt"):
        assert decide_side(STRATEGIES[key], z=z, cost=C, y_hat=yh,
                           lower=lo, upper=hi, z_entry=ze) == FLAT
    # The placebo ignores the forecast and obeys its coin flip.
    p = STRATEGIES["P_random"]
    assert decide_side(p, z=z, cost=C, accept_random=True, z_entry=ze) == LONG
    assert decide_side(p, z=z, cost=C, accept_random=False, z_entry=ze) == FLAT


def test_infinite_interval_always_abstains(cfg):
    """q = inf (too few calibration residuals) must mean abstain, never guess."""
    a3 = STRATEGIES["A3_cp_aci"]
    assert decide_side(a3, z=-3.0, cost=0.004, lower=-np.inf, upper=np.inf,
                       z_entry=cfg.trade.z_entry) == FLAT


# --------------------------------------------------------------------------- test 2


def test_cost_timing_and_return_start(cfg):
    """Costs land on the entry and exit closes; the first return is day t+1.

    Signal on day 2 (z = -3). Entry cost charged on day 2. Day 3 earns the first return.
    """
    # Long enough to hold a position for the full max_hold and still exit inside the
    # fixture, whatever max_hold the config carries.
    n = cfg.trade.max_hold + 8
    # z must stay between z_exit (0.5) and z_entry (2.0) after the signal, or the trade
    # exits by convergence on the very next day and the cost timing cannot be observed.
    z = np.full(n, -1.5)
    z[2] = -3.0                       # the only signal
    f = _frame(z, lower=np.full(n, 0.05), upper=np.full(n, 0.06))

    ra = pd.Series(np.zeros(n), index=f.index)
    rb = pd.Series(np.zeros(n), index=f.index)
    ra.iloc[3] = 0.01                 # a move on day 3 only

    beta = 1.0
    w_a, w_b = hedge_weights(beta)
    leg = cfg.trade.c_leg * (abs(w_a) + abs(w_b))

    res = backtest_pair(f, ra, rb, beta, STRATEGIES["A3_cp_aci"], cfg, "X-Y", 0)
    d = res.daily_returns.to_numpy()

    assert d[0] == 0.0 and d[1] == 0.0, "no return before the signal"
    assert d[2] == pytest.approx(-leg), "entry cost belongs on the signal's close"
    assert d[3] == pytest.approx(w_a * 0.01), "the first return is day t+1, cost-free"
    # max_hold = 5, so entry day 2 -> exit on day 7, carrying the exit cost.
    exit_i = 2 + cfg.trade.max_hold
    assert d[exit_i] == pytest.approx(-leg), "exit cost belongs on the exit close"
    assert res.n_signals == 1 and res.n_accepted == 1

    tr = res.trades.iloc[0]
    assert tr["entry_date"] == f.index[2]
    assert tr["exit_date"] == f.index[exit_i]
    assert tr["holding_days"] == cfg.trade.max_hold
    assert tr["exit_reason"] == "max_hold"
    assert tr["net_return"] == pytest.approx(w_a * 0.01 - 2 * leg)


# --------------------------------------------------------------------------- test 3


def test_a_move_exactly_equal_to_the_buffer_nets_about_zero(cfg):
    """ds == C over the trade must net ~ 0: that is what the buffer is calibrated to.

    The long-spread return is ds / (1 + |beta|), and the round trip costs
    2 * c_leg * (|w_a| + |w_b|) = 2 * c_leg. With C = (2*c_leg + c_slip) * (1 + |beta|),
    a spread move of exactly C gives

        gross = C / (1 + |beta|) = 2*c_leg + c_slip
        net   = gross - 2*c_leg  = c_slip        (the slippage margin, by construction)
    """
    beta = 1.0
    C = cost_buffer(cfg, beta)
    n = 8
    z = np.zeros(n)
    z[1] = -3.0
    f = _frame(z, lower=np.full(n, 1.0), upper=np.full(n, 1.0))   # gate always accepts

    # Put the whole spread move into leg A on day 2: ds = ra - beta*rb = C.
    ra = pd.Series(np.zeros(n), index=f.index)
    rb = pd.Series(np.zeros(n), index=f.index)
    ra.iloc[2] = C

    res = backtest_pair(f, ra, rb, beta, STRATEGIES["A3_cp_aci"], cfg, "X-Y", 0)
    net = float(res.trades.iloc[0]["net_return"])
    assert net == pytest.approx(cfg.trade.c_slip, abs=1e-12), (
        f"a move of exactly C should net the slippage margin, got {net:.6g}"
    )
    # And a move just under the buffer must lose money.
    ra.iloc[2] = C * 0.5
    res2 = backtest_pair(f, ra, rb, beta, STRATEGIES["A3_cp_aci"], cfg, "X-Y", 0)
    assert float(res2.trades.iloc[0]["net_return"]) < 0.0


# --------------------------------------------------------------------------- test 4


def test_stop_loss_exits_and_blocks_reentry(cfg):
    """|z| >= z_stop exits; no re-entry until |z| < z_entry (spec 5.9)."""
    n = 12
    # Signal at 1, blows out past the stop at 3, stays stretched, calms at 8, re-signals at 9.
    z = np.array([0.0, -3.0, -3.5, -4.5, -4.2, -3.0, -2.5, -2.2, -1.0, -3.0, -3.0, 0.0])
    f = _frame(z, lower=np.full(n, 1.0), upper=np.full(n, 1.0))
    ra = pd.Series(np.zeros(n), index=f.index)
    rb = pd.Series(np.zeros(n), index=f.index)

    res = backtest_pair(f, ra, rb, 1.0, STRATEGIES["A3_cp_aci"], cfg, "X-Y", 0)
    trades = res.trades

    assert trades.iloc[0]["exit_reason"] == "stop_loss"
    assert trades.iloc[0]["exit_date"] == f.index[3]

    # Days 4-7 are still stretched beyond z_entry, so they are z-signal EVENTS, but the
    # block must refuse every one of them.
    ev = res.events.set_index("date")
    for i in (4, 5, 6, 7):
        if f.index[i] in ev.index:
            row = ev.loc[f.index[i]]
            assert not bool(row["accepted"]), f"re-entered on day {i} while blocked"
            assert bool(row["blocked_by_stop"])

    # |z| = 1.0 on day 8 clears the block; day 9 may trade again.
    assert len(trades) >= 2, "should re-enter after the block clears"
    assert trades.iloc[1]["entry_date"] == f.index[9]


# --------------------------------------------------------------------------- test 5


def test_no_lookahead_future_returns_cannot_change_past_decisions(cfg):
    """Perturb returns strictly after day t; decisions and P&L up to t are unchanged."""
    n = 20
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, n)
    z[3] = -3.0
    f = _frame(z, lower=np.full(n, 0.05), upper=np.full(n, 0.06))
    ra = pd.Series(rng.normal(0, 0.01, n), index=f.index)
    rb = pd.Series(rng.normal(0, 0.01, n), index=f.index)

    base = backtest_pair(f, ra, rb, 1.0, STRATEGIES["A3_cp_aci"], cfg, "X-Y", 0)

    cut = 10
    ra2, rb2 = ra.copy(), rb.copy()
    ra2.iloc[cut + 1 :] += 0.05          # a large shock, strictly after the cut
    rb2.iloc[cut + 1 :] -= 0.05
    after = backtest_pair(f, ra2, rb2, 1.0, STRATEGIES["A3_cp_aci"], cfg, "X-Y", 0)

    np.testing.assert_allclose(
        base.daily_returns.to_numpy()[: cut + 1],
        after.daily_returns.to_numpy()[: cut + 1], rtol=1e-12,
        err_msg="daily returns up to t moved when FUTURE returns changed",
    )
    # And the accept/reject decisions on those days are identical.
    be = base.events[base.events["date"] <= f.index[cut]]["accepted"].tolist()
    ae = after.events[after.events["date"] <= f.index[cut]]["accepted"].tolist()
    assert be == ae, "gate decisions up to t changed when future returns changed"
    assert not np.allclose(base.daily_returns.to_numpy()[cut + 1 :],
                           after.daily_returns.to_numpy()[cut + 1 :]), \
        "the perturbation did nothing: this test would pass vacuously"


# --------------------------------------------------------------------------- test 6


def test_one_trade_pnl_by_hand(cfg):
    """A single trade whose P&L is worked out by hand, number by number.

    Setup: beta = 1.0, so w_a = +0.5, w_b = -0.5 and |w_a| + |w_b| = 1.0.
    India costs: c_leg = 0.0010, c_slip = 0.0002.

    Day 1: z = -3.0 (<= -2.0) and the interval is [1.0, 1.0], far above
           C = (2*0.0010 + 0.0002) * 2 = 0.0044  ->  LONG at weight 1.
           Entry cost = c_leg * 1.0 * 1 = 0.0010, charged on day 1.
    Day 2: r_a = +0.020, r_b = -0.010
           return = pos * w * (w_a*r_a + w_b*r_b)
                  = 1 * 1 * (0.5*0.020 + (-0.5)*(-0.010))
                  = 0.010 + 0.005 = 0.015
    Day 3: z = 0.0, |z| <= z_exit = 0.5  ->  convergence exit.
           r_a = r_b = 0, so day 3 earns 0 and pays the exit cost 0.0010.

    Net trade return = -0.0010 + 0.015 - 0.0010 = **0.0130**
    Holding days = 2 (days 2 and 3 both count as held).
    """
    n = 6
    z = np.array([0.0, -3.0, -1.5, 0.0, 0.0, 0.0])
    f = _frame(z, lower=np.full(n, 1.0), upper=np.full(n, 1.0))
    ra = pd.Series(np.zeros(n), index=f.index)
    rb = pd.Series(np.zeros(n), index=f.index)
    ra.iloc[2], rb.iloc[2] = 0.020, -0.010

    res = backtest_pair(f, ra, rb, 1.0, STRATEGIES["A3_cp_aci"], cfg, "A-B", 0)
    d = res.daily_returns
    tr = res.trades.iloc[0]

    assert cost_buffer(cfg, 1.0) == pytest.approx(0.0044)
    assert d.iloc[1] == pytest.approx(-0.0010)               # entry cost
    assert d.iloc[2] == pytest.approx(0.015)                 # the move
    assert d.iloc[3] == pytest.approx(-0.0010)               # exit cost, no move
    assert tr["net_return"] == pytest.approx(0.0130)
    assert tr["holding_days"] == 2
    assert tr["exit_reason"] == "convergence"
    assert float(d.sum()) == pytest.approx(0.0130)


# --------------------------------------------------- counterfactuals, sizing, portfolio


def test_rejected_signals_are_logged_with_a_counterfactual(cfg):
    """RQ0 needs the return a REJECTED trade would have made."""
    n = 10
    z = np.zeros(n)
    z[1] = -3.0
    # Interval straddles the buffer -> A3 rejects; A0 accepts the same event.
    f = _frame(z, lower=np.full(n, -0.01), upper=np.full(n, 0.02))
    ra = pd.Series(np.zeros(n), index=f.index)
    rb = pd.Series(np.zeros(n), index=f.index)
    ra.iloc[2] = 0.03

    rej = backtest_pair(f, ra, rb, 1.0, STRATEGIES["A3_cp_aci"], cfg, "A-B", 0)
    acc = backtest_pair(f, ra, rb, 1.0, STRATEGIES["A0_zscore"], cfg, "A-B", 0)

    assert rej.n_signals == 1 and rej.n_accepted == 0
    assert acc.n_signals == 1 and acc.n_accepted == 1
    assert rej.daily_returns.sum() == 0.0, "a rejected trade must cost nothing"

    # The counterfactual is the same number for both: same unit size, same exits.
    cf_r = float(rej.events.iloc[0]["counterfactual_net_return"])
    cf_a = float(acc.events.iloc[0]["counterfactual_net_return"])
    assert cf_r == pytest.approx(cf_a)
    # And it matches what A0 actually earned, since A0 took it at w = 1.
    assert cf_a == pytest.approx(float(acc.trades.iloc[0]["net_return"]), abs=1e-12)
    assert rej.rejection_rate == 1.0 and acc.rejection_rate == 0.0


def test_uncertainty_sizing_shrinks_with_interval_width(cfg):
    a4 = STRATEGIES["A4_cp_aci_sized"]
    h, sig = cfg.features.horizon, 0.01
    scale = 2 * sig * np.sqrt(h)
    narrow = decide_weight(a4, -0.5 * scale * 0.1, 0.5 * scale * 0.1, sig, h)
    wide = decide_weight(a4, -0.5 * scale * 4, 0.5 * scale * 4, sig, h)
    assert 0.0 < wide < narrow <= 1.0
    # u = 1 (interval as wide as the typical h-day move) must give exactly w = 0.5.
    assert decide_weight(a4, -scale / 2, scale / 2, sig, h) == pytest.approx(0.5)
    # Unit-sized rungs ignore the interval completely.
    assert decide_weight(STRATEGIES["A3_cp_aci"], -scale * 9, scale * 9, sig, h) == 1.0
    assert position_weight(0.0) == 1.0
    assert position_weight(float("inf")) == 0.0


def test_a5_halves_the_position_in_a_bear_regime(cfg):
    a5 = STRATEGIES["A5_racspt"]
    h, sig = cfg.features.horizon, 0.01
    scale = 2 * sig * np.sqrt(h)
    args = dict(lower=-scale / 2, upper=scale / 2, sigma_ds=sig, horizon=h,
                risk_multiplier=cfg.regime.risk_multiplier)
    bull = decide_weight(a5, regime="bull", **args)
    bear = decide_weight(a5, regime="bear", **args)
    assert bull == pytest.approx(0.5)            # w = 1/(1+1) = 0.5, r(bull) = 1.0
    assert bear == pytest.approx(0.25)           # r(bear) = 0.5
    # An unknown label must not crash the backtest.
    assert decide_weight(a5, regime="???", **args) == pytest.approx(0.5)


def test_portfolio_divides_by_K_so_empty_slots_earn_zero(cfg):
    idx = pd.bdate_range("2020-01-01", periods=5)
    one = pd.Series(np.full(5, 0.01), index=idx)
    # Two active pairs in a K = 10 portfolio: 80% of capital is idle.
    port = portfolio_returns([one, one], idx, K=10)
    assert np.allclose(port.to_numpy(), 0.002)
    # Dividing by the number of pairs instead would give 0.01 -- a 5x silent leverage.
    assert not np.allclose(port.to_numpy(), 0.01)


def test_position_is_flattened_on_the_last_day(cfg):
    n = 6
    z = np.array([0.0, -3.0, -2.5, -2.5, -2.5, -2.5])   # never converges
    f = _frame(z, lower=np.full(n, 1.0), upper=np.full(n, 1.0))
    ra = pd.Series(np.zeros(n), index=f.index)
    rb = pd.Series(np.zeros(n), index=f.index)
    res = backtest_pair(f, ra, rb, 1.0, STRATEGIES["A3_cp_aci"], cfg, "A-B", 0)
    assert res.trades.iloc[-1]["exit_date"] == f.index[-1]
    assert res.trades.iloc[-1]["exit_reason"] in ("window_end", "max_hold")


# ------------------------------------------------- the event universe must be shared


def test_event_universe_is_identical_across_strategies(cfg):
    """Every strategy must see the SAME z-signal events (spec Section 7's placebo).

    The bug this guards: when events were logged only while flat, a strategy that traded
    a lot stayed in positions and saw FEWER events than one that abstained. Rejection
    rates then had different denominators, and "the placebo accepts at A3's acceptance
    rate" became undefined because the two did not share an event set.
    """
    rng = np.random.default_rng(11)
    n = 120
    z = rng.normal(0, 1.6, n)
    f = _frame(z, lower=np.full(n, 0.05), upper=np.full(n, 0.06))
    ra = pd.Series(rng.normal(0, 0.01, n), index=f.index)
    rb = pd.Series(rng.normal(0, 0.01, n), index=f.index)

    dates = {}
    for key in ("A0_zscore", "A1_ml_point", "A2_cp_split", "A3_cp_aci",
                "A4_cp_aci_sized"):
        r = backtest_pair(f, ra, rb, 1.0, STRATEGIES[key], cfg, "A-B", 0)
        dates[key] = list(r.events["date"])
        assert r.n_signals == r.n_accepted + r.n_rejected + r.n_unavailable

    first = dates["A0_zscore"]
    assert len(first) > 5, "the fixture should generate several crossings"
    for key, d in dates.items():
        assert d == first, f"{key} saw a different event set from A0"


def test_events_are_crossings_not_every_stretched_day(cfg):
    """A spread that stays stretched for days is ONE event, not one per day."""
    n = 12
    z = np.array([0.0, -3.0, -3.0, -3.0, -3.0, -0.2, 0.0, -3.0, -3.0, 0.0, 0.0, 0.0])
    f = _frame(z, lower=np.full(n, 1.0), upper=np.full(n, 1.0))
    ra = pd.Series(np.zeros(n), index=f.index)
    rb = pd.Series(np.zeros(n), index=f.index)
    res = backtest_pair(f, ra, rb, 1.0, STRATEGIES["A0_zscore"], cfg, "A-B", 0)
    # Two crossings: day 1 and day 7. Days 2-4 and 8 are continuations.
    assert res.n_signals == 2
    assert list(res.events["date"]) == [f.index[1], f.index[7]]


def test_rejection_rate_excludes_events_the_gate_never_ruled_on(cfg):
    """in_position / blocked_stop events are outside the rejection-rate denominator."""
    n = 14
    # Crossing at 1 (taken), still stretched at 6 after a dip -> a second crossing while
    # the first trade is still open would be "in_position".
    z = np.array([0.0, -3.0, -1.5, -1.5, -1.5, -1.5, -3.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    f = _frame(z, lower=np.full(n, 1.0), upper=np.full(n, 1.0))
    ra = pd.Series(np.zeros(n), index=f.index)
    rb = pd.Series(np.zeros(n), index=f.index)
    res = backtest_pair(f, ra, rb, 1.0, STRATEGIES["A0_zscore"], cfg, "A-B", 0)

    statuses = list(res.events["status"])
    assert "accepted" in statuses
    assert res.n_signals == len(res.events)
    # A0 never rejects, so its rejection rate is 0 regardless of unavailable events.
    assert res.rejection_rate == 0.0
    # And unavailable events carry a counterfactual all the same, so RQ0 could still
    # use them if a future analysis wanted to.
    assert res.events["counterfactual_net_return"].notna().all()


def test_unavailable_events_are_not_counted_as_gate_rejections(cfg):
    n = 10
    z = np.array([0.0, -3.0, -1.5, -1.5, -3.0, -1.5, 0.0, 0.0, 0.0, 0.0])
    f = _frame(z, lower=np.full(n, 1.0), upper=np.full(n, 1.0))
    ra = pd.Series(np.zeros(n), index=f.index)
    rb = pd.Series(np.zeros(n), index=f.index)
    res = backtest_pair(f, ra, rb, 1.0, STRATEGIES["A0_zscore"], cfg, "A-B", 0)
    ev = res.events
    assert (ev.loc[ev["status"] == "in_position", "gate_ruled"] == False).all()  # noqa: E712
    assert res.n_unavailable >= 1
