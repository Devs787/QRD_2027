"""Event-driven backtest for one pair over one trading window (spec Section 6).

Ported from ``backtest_one_pair`` in the prototype, with the three additions the porting
map (spec 4.1) requires: a **stop-loss** with a re-entry block, an event log that records
**every z-signal event including the rejected ones**, and a **counterfactual return** for
each event so RQ0 can compare the trades the gate accepted against the ones it refused.

The z-signal event universe is strategy-independent
---------------------------------------------------
An event is a **crossing**: a day where ``|z| >= z_entry`` and the previous day's
``|z| < z_entry``. That definition does not depend on whether a strategy happens to hold
a position, and it has to be that way.

The earlier version logged an event only when the pair was flat, which made the event set
itself a function of the strategy: A0 takes every signal, so it is usually in a position
and *sees fewer events* (180), while A3 abstains constantly, stays flat and sees far more
(323). Two consequences, both fatal to the headline:

* rejection rates were not comparable across strategies -- the denominators differed;
* the placebo is specified (spec Section 7) to accept "with probability = A3's acceptance
  rate in that window", which is undefined if A3 and the placebo see different event sets.

Each strategy now records a **status** for every event in the common universe:
``accepted``, ``rejected_gate`` (flat, and the gate refused), ``in_position`` (the slot
was busy) or ``blocked_stop``. RQ0 compares ``accepted`` against ``rejected_gate``, the
two groups where the gate actually had a say, and the placebo matches its acceptance rate
on the same denominator.

The counterfactual is the point of this module
----------------------------------------------
The headline claim (RQ0) is "trades the gate accepts earn more than trades it rejects".
Answering that needs the return a rejected trade *would have made* -- which only exists if
something simulates it. So every z-signal event, accepted or not, is replayed with
``w = 1`` under the same exit rules, and the result is stored next to the accept flag.
Rejected events cost nothing and appear in no return series; they exist purely as the
control group.

Timing, stated once and obeyed everywhere (spec 6.1)
----------------------------------------------------
A decision is taken at **close t** using data through close t. The position is on from
close t, so it earns the return of day **t+1** first::

    r_t^pair = pos_{t-1} * w * (w_a * r_{a,t} + w_b * r_{b,t})

Costs are charged at the close where the position opens and again where it closes
(spec 6.2), each as ``c_leg * (|w_a| + |w_b|) * w``. With normalised weights
``|w_a| + |w_b| = 1``, so a round trip costs ``2 * c_leg * w`` of gross exposure --
exactly the quantity the cost buffer in ``strategy.cost_buffer`` is built to clear.

Exits, checked in this order at each close while in a position (spec 5.9):

1. **stop-loss** ``|z| >= z_stop`` -- exit, and **block re-entry** on this pair until
   ``|z| < z_entry``. Without the block the strategy would re-enter the next day on the
   same diverging spread and compound the loss.
2. **convergence** ``|z| <= z_exit`` -- the trade worked, take it off.
3. **time** ``holding_days >= max_hold``.

On the last day of the window every position is flattened (spec 5.9).

Data structures
---------------
Daily returns are a ``numpy`` array indexed by position, converted to a ``pd.Series`` at
the end: the loop writes to it on every iteration, and per-element ``Series.loc``
assignment is roughly two orders of magnitude slower than array indexing. The trade and
event logs are ``list[dict]`` appended in the loop and turned into DataFrames once, for
the same reason a DataFrame is a bad accumulator (every append reallocates).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Config
from .strategy import (
    FLAT,
    LONG,
    SHORT,
    StrategySpec,
    cost_buffer,
    decide_side,
    decide_weight,
    hedge_weights,
)


@dataclass
class PairBacktestResult:
    """Everything one pair's backtest produced, kept together.

    ``daily_returns`` is net of costs and indexed by trading date -- it is what the
    portfolio layer sums. ``trades`` is one row per *executed* trade. ``events`` is one
    row per **z-signal event**, executed or not, and is the RQ0 input.
    """

    daily_returns: pd.Series
    trades: pd.DataFrame
    events: pd.DataFrame
    n_signals: int = 0        # all crossings (same for every strategy)
    n_accepted: int = 0
    n_rejected: int = 0       # flat and the gate said no
    n_unavailable: int = 0    # in a position or stop-blocked

    @property
    def rejection_rate(self) -> float:
        """Rejected / (accepted + rejected) over events the gate actually ruled on.

        **Not** rejections over all days, which is what the prototype measured and which
        the spec explicitly corrects: a pair that is rarely stretched looks like a
        high-rejection strategy under the old definition even if it accepts every signal
        it ever sees.

        Events where the pair was already in a position, or blocked by the stop-loss, are
        excluded from both numerator and denominator: the gate expressed no opinion on
        them, so counting them would measure slot availability rather than selectivity.
        """
        ruled = self.n_accepted + self.n_rejected
        if ruled == 0:
            return float("nan")
        return self.n_rejected / ruled


def _counterfactual_return(
    pos: int,
    start: int,
    ra: np.ndarray,
    rb: np.ndarray,
    z: np.ndarray,
    w_a: float,
    w_b: float,
    cfg: Config,
) -> Tuple[float, int, str]:
    """Replay one signal with ``w = 1`` under the spec-5.9 exits. No state, no side effects.

    Returns ``(net_return, holding_days, exit_reason)``. Used for **every** z-signal
    event -- accepted or rejected -- so RQ0 compares like with like: the same unit size
    and the same exit rules, differing only in whether the gate let the trade through.

    Entry is at close ``start``; the first return earned is day ``start + 1``.
    """
    t = cfg.trade
    gross = 0.0
    held = 0
    reason = "window_end"
    n = len(ra)
    for j in range(start + 1, n):
        gross += pos * (w_a * ra[j] + w_b * rb[j])
        held += 1
        zj = z[j]
        if np.isfinite(zj) and abs(zj) >= t.z_stop:
            reason = "stop_loss"
            break
        if np.isfinite(zj) and abs(zj) <= t.z_exit:
            reason = "convergence"
            break
        if held >= t.max_hold:
            reason = "max_hold"
            break
    costs = 2.0 * t.c_leg * (abs(w_a) + abs(w_b))
    return float(gross - costs), held, reason


def backtest_pair(
    forecasts: pd.DataFrame,
    returns_a: pd.Series,
    returns_b: pd.Series,
    beta: float,
    spec: StrategySpec,
    cfg: Config,
    pair_name: str = "",
    window: int = -1,
    placebo_accept: Optional[np.ndarray] = None,
) -> PairBacktestResult:
    """Run one strategy on one pair over one trading window.

    ``forecasts`` is the per-day frame from ``walkforward.run_pair_conformal``: it carries
    ``zscore``, ``y_hat``, ``lower``, ``upper``, ``spread_volatility`` and ``regime``,
    indexed by trading date. ``returns_a`` / ``returns_b`` are the two legs' daily log
    returns on the same dates.

    ``placebo_accept`` is a pre-drawn boolean array, one per trading day, used only by
    ``P_random``. It is drawn by the caller from a seeded generator so the placebo is
    reproducible and so all 200 placebo seeds can reuse one backtest path.
    """
    if cfg.execution.enabled:   # Step 5 explicit-cost model; frozen configs never enter
        from .execution import backtest_pair_exec
        return backtest_pair_exec(forecasts, returns_a, returns_b, beta, spec, cfg,
                                  pair_name=pair_name, window=window,
                                  placebo_accept=placebo_accept)

    t = cfg.trade
    w_a, w_b = hedge_weights(beta)
    cost = cost_buffer(cfg, beta)
    leg_cost = cfg.trade.c_leg * (abs(w_a) + abs(w_b))
    risk_mult = cfg.regime.risk_multiplier

    dates = forecasts.index
    n = len(dates)
    z = forecasts["zscore"].to_numpy(dtype="float64")
    y_hat = forecasts["y_hat"].to_numpy(dtype="float64") if "y_hat" in forecasts else np.full(n, np.nan)
    lo = forecasts["lower"].to_numpy(dtype="float64") if "lower" in forecasts else np.full(n, np.nan)
    hi = forecasts["upper"].to_numpy(dtype="float64") if "upper" in forecasts else np.full(n, np.nan)
    # The GATE reads the decision-level interval; SIZING reads the calibration-level one,
    # because u_t is defined against the nominal interval width (spec 5.8) and must stay
    # comparable across any alpha_gate sweep.
    glo = (forecasts["gate_lower"].to_numpy(dtype="float64")
           if "gate_lower" in forecasts else lo)
    ghi = (forecasts["gate_upper"].to_numpy(dtype="float64")
           if "gate_upper" in forecasts else hi)
    sig_ds = (forecasts["spread_volatility"].to_numpy(dtype="float64")
              if "spread_volatility" in forecasts else np.full(n, np.nan))
    regimes = (forecasts["regime"].to_numpy() if "regime" in forecasts
               else np.full(n, None, dtype=object))

    ra = returns_a.reindex(dates).to_numpy(dtype="float64")
    rb = returns_b.reindex(dates).to_numpy(dtype="float64")
    ra = np.nan_to_num(ra, nan=0.0)
    rb = np.nan_to_num(rb, nan=0.0)

    daily = np.zeros(n, dtype="float64")
    trades: List[Dict[str, object]] = []
    events: List[Dict[str, object]] = []

    # The event universe: a CROSSING of the entry threshold. Computed up front from z
    # alone, so it is identical for every strategy on this pair and window.
    absz = np.abs(z)
    stretched = np.isfinite(z) & (absz >= t.z_entry)
    crossing = stretched.copy()
    crossing[1:] &= ~stretched[:-1]      # today stretched, yesterday not

    pos = FLAT
    weight = 0.0
    held = 0
    entry_i = -1
    entry_z = np.nan
    trade_pnl = 0.0
    blocked = False          # stop-loss re-entry block, cleared when |z| < z_entry
    n_signals = 0
    n_accepted = 0
    n_rejected = 0
    n_unavailable = 0

    for i in range(n):
        # ---- 1. earn today's return on yesterday's position -----------------------
        if pos != FLAT:
            r = pos * weight * (w_a * ra[i] + w_b * rb[i])
            daily[i] += r
            trade_pnl += r
            held += 1

        zi = z[i]

        # ---- 2. clear the stop-loss block once the spread calms down --------------
        if blocked and np.isfinite(zi) and abs(zi) < t.z_entry:
            blocked = False

        # ---- 3. exits, in the spec's order ---------------------------------------
        if pos != FLAT:
            reason = ""
            if np.isfinite(zi) and abs(zi) >= t.z_stop:
                reason, blocked = "stop_loss", True
            elif np.isfinite(zi) and abs(zi) <= t.z_exit:
                reason = "convergence"
            elif held >= t.max_hold:
                reason = "max_hold"
            elif i == n - 1:
                reason = "window_end"      # flatten on the last day (spec 5.9)

            if reason:
                c = leg_cost * weight
                daily[i] -= c
                trade_pnl -= c
                trades.append({
                    "window": window, "pair": pair_name, "strategy": spec.key,
                    "entry_date": dates[entry_i], "exit_date": dates[i],
                    "side": "LONG_SPREAD" if pos == LONG else "SHORT_SPREAD",
                    "entry_z": entry_z, "exit_z": zi, "holding_days": held,
                    "weight": weight, "net_return": trade_pnl, "exit_reason": reason,
                })
                pos, weight, held, entry_i, trade_pnl = FLAT, 0.0, 0, -1, 0.0

        # ---- 4. is this a z-signal event? ----------------------------------------
        # Logged for EVERY strategy on every crossing, whatever the position state, so
        # the event universe is common and rejection rates are comparable.
        if crossing[i] and i < n - 1:
            n_signals += 1
            want = LONG if zi <= -t.z_entry else SHORT
            cf_ret, cf_days, cf_reason = _counterfactual_return(
                want, i, ra, rb, z, w_a, w_b, cfg
            )
            w = decide_weight(spec, lo[i], hi[i], sig_ds[i], cfg.features.horizon,
                              regime=regimes[i], risk_multiplier=risk_mult)

            if pos != FLAT:
                status, side = "in_position", FLAT
                n_unavailable += 1
            elif blocked:
                status, side = "blocked_stop", FLAT
                n_unavailable += 1
            else:
                draw = None if placebo_accept is None else bool(placebo_accept[i])
                side = decide_side(
                    spec, z=zi, cost=cost, y_hat=y_hat[i], lower=glo[i], upper=ghi[i],
                    accept_random=draw, z_entry=t.z_entry,
                )
                if side != FLAT and w > 0.0:
                    status = "accepted"
                    n_accepted += 1
                else:
                    status, side = "rejected_gate", FLAT
                    n_rejected += 1

            events.append({
                "window": window, "pair": pair_name, "strategy": spec.key,
                "date": dates[i], "side": "LONG_SPREAD" if want == LONG else "SHORT_SPREAD",
                "z": zi, "y_hat": y_hat[i], "lower": lo[i], "upper": hi[i],
                "gate_lower": glo[i], "gate_upper": ghi[i],
                "cost_buffer": cost, "regime": regimes[i], "weight": w,
                "status": status,
                "accepted": bool(status == "accepted"),
                "gate_ruled": bool(status in ("accepted", "rejected_gate")),
                "blocked_by_stop": bool(status == "blocked_stop"),
                "counterfactual_net_return": cf_ret,
                "counterfactual_days": cf_days,
                "counterfactual_exit": cf_reason,
            })

            if status == "accepted":
                pos, weight, held, entry_i, entry_z = side, w, 0, i, zi
                trade_pnl = 0.0
                c = leg_cost * weight
                daily[i] -= c          # entry cost at the opening close (spec 6.2)
                trade_pnl -= c

    return PairBacktestResult(
        daily_returns=pd.Series(daily, index=dates, name=f"{pair_name}:{spec.key}"),
        trades=pd.DataFrame(trades),
        events=pd.DataFrame(events),
        n_signals=n_signals,
        n_accepted=n_accepted,
        n_rejected=n_rejected,
        n_unavailable=n_unavailable,
    )


def portfolio_returns(
    pair_returns: Sequence[pd.Series], dates: pd.DatetimeIndex, K: int
) -> pd.Series:
    """Equal-capital portfolio of K slots: ``sum(pair returns) / K`` (spec 6.3).

    Dividing by the **configured** K rather than by the number of pairs actually selected
    is deliberate: empty slots earn 0. A window that finds only 5 pairs genuinely has half
    its capital idle, and dividing by 5 would quietly lever the strategy up in exactly the
    windows where the opportunity set was thinnest -- flattering precisely the hardest
    periods. India fills ~8.5 of 10 slots, so this matters for the India/US comparison.
    """
    total = pd.Series(0.0, index=dates)
    for s in pair_returns:
        total = total.add(s.reindex(dates).fillna(0.0), fill_value=0.0)
    return total / float(K)
