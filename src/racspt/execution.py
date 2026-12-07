"""Explicit execution costs and execution delay (Step 5, research/30y branch).

Used only when ``cfg.execution.enabled`` is True; frozen configs never reach this module,
and backtest.backtest_pair's own code path is untouched.

Cost accounting, stated once (fractions of gross notional; hedge weights |w_a|+|w_b| = 1):

    per side (entry OR exit) of a trade of weight w:
        side_cost = w * (commission_bp + half_spread_bp + slippage_bp) * 1e-4
    per trading day held:
        borrow    = w * short_notional * borrow_fee_annual / days_per_year
        short_notional = sum over legs of max(-pos * w_leg, 0)
    round trip = 2 * side_cost + sum of daily borrow

``trade.c_leg`` and ``trade.c_slip`` are NOT used here. They lumped commission + spread
(c_leg) and slippage (c_slip, which the frozen backtest never actually deducted).
Using them as well would count the same costs twice.

Timing with ``delay_days = d``: a decision taken at close t (entry or exit) is executed at
close t + d, at that close's price. A position entered at close e earns its first return on
day e + 1; a position whose exit is executed at close x earns day x's return and then
pays the exit cost. Positions are flattened at the window's last close if the delayed
execution would fall outside the window (the window's data ends there).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import Config
from .strategy import FLAT, LONG, StrategySpec, decide_side, decide_weight, hedge_weights


def side_cost_rate(cfg: Config) -> float:
    """Cost of one side (entry or exit) per unit gross notional."""
    e = cfg.execution
    return (e.commission_bp + e.half_spread_bp + e.slippage_bp) * 1e-4


def borrow_rate_daily(cfg: Config) -> float:
    e = cfg.execution
    return e.borrow_fee_annual / float(e.days_per_year)


def short_notional(pos: int, w_a: float, w_b: float) -> float:
    """Share of gross exposure that is SHORT for a position of sign ``pos``."""
    return max(-pos * w_a, 0.0) + max(-pos * w_b, 0.0)


def cost_buffer_exec(cfg: Config, beta: float) -> float:
    """Round-trip cost in SPREAD units, the explicit-cost analogue of strategy.cost_buffer.

    ``(2 * side_cost + borrow for max_hold days on the larger leg) * (1 + |beta|)``.
    The larger leg is used for borrow because the side is not known when the buffer is
    computed; it is the conservative choice.
    """
    w_a, w_b = hedge_weights(beta)
    rt = 2.0 * side_cost_rate(cfg) + borrow_rate_daily(cfg) * cfg.trade.max_hold * max(
        abs(w_a), abs(w_b))
    return rt * (1.0 + abs(float(beta)))


def _exit_reason(zj: float, held: int, cfg: Config) -> str:
    t = cfg.trade
    if np.isfinite(zj) and abs(zj) >= t.z_stop:
        return "stop_loss"
    if np.isfinite(zj) and abs(zj) <= t.z_exit:
        return "convergence"
    if held >= t.max_hold:
        return "max_hold"
    return ""


def counterfactual_exec(pos: int, start: int, ra: np.ndarray, rb: np.ndarray,
                        z: np.ndarray, w_a: float, w_b: float,
                        cfg: Config) -> Tuple[float, int, str, float, float]:
    """Replay one signal at w = 1 with delay and explicit costs.

    Returns ``(net, days_to_outcome, reason, trading_cost, borrow_cost)``.
    ``days_to_outcome`` is counted from the SIGNAL close to the close on which the exit
    is executed, which is the day the outcome becomes known.
    """
    d = cfg.execution.delay_days
    n = len(ra)
    e = min(start + d, n - 1)
    sc, bd = side_cost_rate(cfg), borrow_rate_daily(cfg) * short_notional(pos, w_a, w_b)
    gross, borrow, held, reason, exit_at = 0.0, 0.0, 0, "window_end", n - 1
    j = e + 1
    while j < n:
        gross += pos * (w_a * ra[j] + w_b * rb[j])
        borrow += bd
        held += 1
        if exit_at == n - 1 and reason == "window_end":
            r = _exit_reason(z[j], held, cfg)
            if r:
                reason, exit_at = r, min(j + d, n - 1)
        if j >= exit_at and reason != "window_end":
            break
        j += 1
    trading = 2.0 * sc
    return float(gross - trading - borrow), int(min(j, n - 1) - start), reason, trading, borrow


def backtest_pair_exec(forecasts: pd.DataFrame, returns_a: pd.Series, returns_b: pd.Series,
                       beta: float, spec: StrategySpec, cfg: Config, pair_name: str = "",
                       window: int = -1, placebo_accept: Optional[np.ndarray] = None):
    """backtest.backtest_pair with delayed execution and explicit costs.

    Same event universe, gate, sizing and exit rules as the frozen function; only WHEN
    orders fill and WHAT they cost differ.
    """
    from .backtest import PairBacktestResult

    t, d = cfg.trade, cfg.execution.delay_days
    w_a, w_b = hedge_weights(beta)
    cost = cost_buffer_exec(cfg, beta)
    sc = side_cost_rate(cfg)
    risk_mult = cfg.regime.risk_multiplier

    dates = forecasts.index
    n = len(dates)
    col = lambda c, alt=None: (forecasts[c].to_numpy(dtype="float64") if c in forecasts  # noqa: E731
                               else (alt if alt is not None else np.full(n, np.nan)))
    z, y_hat, lo, hi = col("zscore"), col("y_hat"), col("lower"), col("upper")
    glo, ghi = col("gate_lower", lo), col("gate_upper", hi)
    sig_ds = col("spread_volatility")
    regimes = (forecasts["regime"].to_numpy() if "regime" in forecasts
               else np.full(n, None, dtype=object))
    ra = np.nan_to_num(returns_a.reindex(dates).to_numpy(dtype="float64"), nan=0.0)
    rb = np.nan_to_num(returns_b.reindex(dates).to_numpy(dtype="float64"), nan=0.0)

    daily = np.zeros(n)
    trades: List[Dict[str, object]] = []
    events: List[Dict[str, object]] = []
    absz = np.abs(z)
    stretched = np.isfinite(z) & (absz >= t.z_entry)
    crossing = stretched.copy()
    crossing[1:] &= ~stretched[:-1]

    pos, weight, held, entry_i, entry_z, decided_i = FLAT, 0.0, 0, -1, np.nan, -1
    trade_pnl = trade_cost = trade_borrow = 0.0
    pend_entry: Optional[Tuple[int, int, float, float]] = None   # (exec_i, side, w, z)
    pend_exit: Optional[Tuple[int, str, float]] = None           # (exec_i, reason, exit_z)
    blocked = False
    n_signals = n_accepted = n_rejected = n_unavailable = 0

    def close_trade(i: int, reason: str, exit_z: float) -> None:
        nonlocal pos, weight, held, entry_i, trade_pnl, trade_cost, trade_borrow, pend_exit
        c = sc * weight
        daily[i] -= c
        trade_pnl -= c
        trade_cost += c
        trades.append({
            "window": window, "pair": pair_name, "strategy": spec.key,
            "entry_date": dates[entry_i], "exit_date": dates[i],
            "side": "LONG_SPREAD" if pos == LONG else "SHORT_SPREAD",
            "entry_z": entry_z, "exit_z": exit_z, "holding_days": held,
            "weight": weight, "net_return": trade_pnl, "exit_reason": reason,
            "decision_date": dates[decided_i], "cost_trading": trade_cost,
            "cost_borrow": trade_borrow,
        })
        pos, weight, held, entry_i, pend_exit = FLAT, 0.0, 0, -1, None
        trade_pnl = trade_cost = trade_borrow = 0.0

    for i in range(n):
        # 1. earn today's return (and pay today's borrow) on the position held overnight
        if pos != FLAT:
            r = pos * weight * (w_a * ra[i] + w_b * rb[i])
            b = weight * short_notional(pos, w_a, w_b) * borrow_rate_daily(cfg)
            daily[i] += r - b
            trade_pnl += r - b
            trade_borrow += b
            held += 1
        zi = z[i]
        if blocked and np.isfinite(zi) and abs(zi) < t.z_entry:
            blocked = False

        # 2. fills scheduled for today's close
        if pend_exit is not None and pend_exit[0] == i:
            close_trade(i, pend_exit[1], pend_exit[2])
        if pend_entry is not None and pend_entry[0] == i:
            _, side, w, ez = pend_entry
            pos, weight, held, entry_i, entry_z = side, w, 0, i, ez
            c = sc * weight
            daily[i] -= c
            trade_pnl, trade_cost, trade_borrow = -c, c, 0.0
            pend_entry = None

        # 3. exit decisions (the fill is d closes later)
        if pos != FLAT and pend_exit is None:
            reason = _exit_reason(zi, held, cfg) if held > 0 else ""
            if reason == "stop_loss":
                blocked = True
            if not reason and i == n - 1:
                reason = "window_end"
            if reason:
                if d == 0 or i + d > n - 1:
                    close_trade(i, reason, zi)
                else:
                    pend_exit = (i + d, reason, zi)
        if pos != FLAT and i == n - 1:          # delayed exit would fall outside the window
            close_trade(i, pend_exit[1] if pend_exit else "window_end", zi)

        # 4. z-signal events (same universe as the frozen backtest)
        # A signal is tradable only if its fill (close i + d) comes BEFORE the window's last
        # close, where every position is flattened; for d = 0 this is the frozen
        # "i < n - 1" rule. Bug fixed 2026-12-07: with d >= 1 a signal on day n-1-d was
        # filled on the last close and closed there at once, booking a round-trip cost for
        # a trade with no exposure (and with d >= 2 the fill was also clipped onto that day).
        # Found by audit_costs on the India/US d=2 run; results/audit_india_us/costs_v1 and
        # results/research_30y/step5_costs_v1 predate the fix.
        if crossing[i] and i < n - 1 - d:
            n_signals += 1
            want = LONG if zi <= -t.z_entry else -LONG
            cf = counterfactual_exec(want, i, ra, rb, z, w_a, w_b, cfg)
            w = decide_weight(spec, lo[i], hi[i], sig_ds[i], cfg.features.horizon,
                              regime=regimes[i], risk_multiplier=risk_mult)
            if pos != FLAT or pend_entry is not None:
                status, side = "in_position", FLAT
                n_unavailable += 1
            elif blocked:
                status, side = "blocked_stop", FLAT
                n_unavailable += 1
            else:
                draw = None if placebo_accept is None else bool(placebo_accept[i])
                side = decide_side(spec, z=zi, cost=cost, y_hat=y_hat[i], lower=glo[i],
                                   upper=ghi[i], accept_random=draw, z_entry=t.z_entry)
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
                "gate_lower": glo[i], "gate_upper": ghi[i], "cost_buffer": cost,
                "regime": regimes[i], "weight": w, "status": status,
                "accepted": bool(status == "accepted"),
                "gate_ruled": bool(status in ("accepted", "rejected_gate")),
                "blocked_by_stop": bool(status == "blocked_stop"),
                "counterfactual_net_return": cf[0], "counterfactual_days": cf[1],
                "counterfactual_exit": cf[2], "counterfactual_cost_trading": cf[3],
                "counterfactual_cost_borrow": cf[4],
            })
            if status == "accepted":
                decided_i = i
                if d == 0:
                    pos, weight, held, entry_i, entry_z = side, w, 0, i, zi
                    c = sc * weight
                    daily[i] -= c
                    trade_pnl, trade_cost, trade_borrow = -c, c, 0.0
                else:
                    pend_entry = (i + d, side, w, zi)

    return PairBacktestResult(
        daily_returns=pd.Series(daily, index=dates, name=f"{pair_name}:{spec.key}"),
        trades=pd.DataFrame(trades), events=pd.DataFrame(events), n_signals=n_signals,
        n_accepted=n_accepted, n_rejected=n_rejected, n_unavailable=n_unavailable)
