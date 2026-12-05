"""Entry decisions and position sizing: the ablation ladder A0-A5 and the placebo.

Spec 5.7 (decision rule), 5.8 (sizing) and Section 7 (what each rung isolates).

What this module is and is not
------------------------------
It is **pure decision logic**: given today's z-score, point forecast and conformal
interval, should a flat pair open a position, on which side, and at what weight? It
holds no state, touches no prices, and knows nothing about open positions or costs
already paid -- ``backtest.py`` owns all of that. Keeping the two apart is what makes the
six M4 acceptance tests possible: a decision can be checked against a hand-built z and
interval sequence with no backtest machinery in the way.

The ladder (spec Section 7). Every rung uses the same pairs, exits and costs; only the
gate and the sizing change, so each step isolates exactly one component:

======================  =====================================  ==========  ============
key                     gate                                   size        isolates
======================  =====================================  ==========  ============
``A0_zscore``           |z| >= z_entry                         1           baseline
``A1_ml_point``         z and the point forecast clears C      1           point forecast
``A2_cp_split``         z and the C1 interval clears C         1           uncertainty
``A3_cp_aci``           z and the C2 interval clears C         1           adaptivity
``P_random``            z and a coin flip at A3's accept rate  1           **placebo**
``A4_cp_aci_sized``     as A3                                  w_t         sizing
``A5_racspt``           z and the C3 interval clears C         w_t * r(g)  regimes
======================  =====================================  ==========  ============

The placebo is the rung that makes the whole exercise honest. Any filter that trades less
will look better on risk-adjusted terms simply by being out of the market more; comparing
A3 against random abstention *at the same rejection rate* is what separates "the gate
picks good trades" from "the gate trades less".

Why the specs are frozen dataclasses in a module-level dict
-----------------------------------------------------------
``STRATEGIES`` maps key -> ``StrategySpec``. A dict because lookup is by name (the config
lists strategy keys as strings) and because the set is fixed and small. Frozen dataclasses
rather than loose tuples so that ``spec.sizing`` reads as itself at the call site, and so
a typo in a gate name fails at import rather than silently selecting a different rung.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .config import Config

# Side encoding. +1 = long the spread (buy i, short beta*j), -1 = short the spread,
# 0 = abstain. Integers rather than strings: they multiply directly into the return
# calculation in backtest.py, so the sign IS the position.
LONG, SHORT, FLAT = 1, -1, 0


@dataclass(frozen=True)
class StrategySpec:
    """One rung of the ablation ladder."""

    key: str
    gate: str                 # "z" | "point" | "interval" | "random"
    interval_mode: str        # "" | "split" | "aci" | "regime_aci"
    sizing: str               # "unit" | "uncertainty"
    regime_feature: bool      # include the regime one-hot in the model's features
    regime_multiplier: bool   # scale the weight by r(g_t)
    description: str

    @property
    def needs_model(self) -> bool:
        """A0 is pure z-score: it never calls the forecaster."""
        return self.gate in ("point", "interval")


STRATEGIES: Dict[str, StrategySpec] = {
    "A0_zscore": StrategySpec(
        "A0_zscore", "z", "", "unit", False, False,
        "conventional baseline: trade whenever |z| >= z_entry"),
    "A1_ml_point": StrategySpec(
        "A1_ml_point", "point", "aci", "unit", False, False,
        "value of the point forecast alone (no uncertainty)"),
    "A2_cp_split": StrategySpec(
        "A2_cp_split", "interval", "split", "unit", False, False,
        "value of uncertainty at a fixed alpha (C1)"),
    "A3_cp_aci": StrategySpec(
        "A3_cp_aci", "interval", "aci", "unit", False, False,
        "value of adaptivity (C2)"),
    "P_random": StrategySpec(
        "P_random", "random", "aci", "unit", False, False,
        "placebo: abstain at random at A3's acceptance rate"),
    "A4_cp_aci_sized": StrategySpec(
        "A4_cp_aci_sized", "interval", "aci", "uncertainty", False, False,
        "value of sizing by interval width"),
    "A5_racspt": StrategySpec(
        "A5_racspt", "interval", "regime_aci", "uncertainty", True, True,
        "full method: regime-conditional calibration, regime feature, regime sizing"),
}


# ----------------------------------------------------------------------------------
# Cost buffer and sizing
# ----------------------------------------------------------------------------------


def cost_buffer(cfg: Config, beta: float) -> float:
    """``C = (2*c_leg + c_slip) * (1 + |beta|)``, in **spread units** (spec 5.7).

    Where the ``(1 + |beta|)`` comes from. The normalised hedge weights are
    ``w_a = 1/(1+|beta|)`` and ``w_b = -beta/(1+|beta|)``, so gross exposure is 1 and the
    long-spread return is approximately ``(r_a - beta*r_b)/(1+|beta|) = ds/(1+|beta|)``.
    A round trip costs ``2*c_leg`` on that gross exposure, so breaking even needs

        ds / (1 + |beta|) > 2*c_leg      i.e.      ds > 2*c_leg * (1 + |beta|)

    The slippage term is added once more on top. The buffer is therefore **not** a
    constant across pairs: a pair with beta = 2 must move three times as far in spread
    terms as a pair with beta = 0 to clear the same cost.

    The spec calls this ``C`` and notes the symbol clashes with the calibration set in
    the draft; the paper should rename one of them.
    """
    return (2.0 * cfg.trade.c_leg + cfg.trade.c_slip) * (1.0 + abs(float(beta)))


def hedge_weights(beta: float) -> Tuple[float, float]:
    """``(w_a, w_b) = (1/(1+|beta|), -beta/(1+|beta|))``: gross exposure exactly 1."""
    gross = 1.0 + abs(float(beta))
    return 1.0 / gross, -float(beta) / gross


def normalised_uncertainty(lower: float, upper: float, sigma_ds: float, horizon: int) -> float:
    """``u_t = (U - L) / (2 * sigma_ds * sqrt(h))`` (spec 5.8).

    The denominator is the spread's own expected h-day movement, so ``u`` is a *relative*
    measure: "how wide is my interval compared with how much this spread normally moves
    over the holding period?". Without that normalisation a volatile pair would always be
    sized down, which would be a volatility filter wearing an uncertainty costume.

    Returns ``inf`` when the scale is zero or the interval is infinite, which sizes the
    position to zero rather than producing a NaN that would silently poison a return
    series.
    """
    if not np.isfinite(lower) or not np.isfinite(upper):
        return float("inf")
    scale = 2.0 * float(sigma_ds) * np.sqrt(float(horizon))
    if not np.isfinite(scale) or scale <= 0.0:
        return float("inf")
    return float((upper - lower) / scale)


def position_weight(u: float) -> float:
    """``w = 1 / (1 + u)`` clipped to [0, 1] (spec 5.8, the prototype's form).

    Monotone decreasing in uncertainty: a perfectly sharp forecast (u = 0) gets the full
    unit position, and ``u = 1`` -- an interval as wide as the spread's typical h-day move
    -- gets half. There is no free parameter, which is the point: the spec's eq. 18
    (``min(1, kappa/(width + eps))``) introduced a tunable ``kappa`` that the code never
    had, and the paper is being corrected to this formula instead.
    """
    if not np.isfinite(u) or u < 0.0:
        return 0.0
    return float(np.clip(1.0 / (1.0 + u), 0.0, 1.0))


# ----------------------------------------------------------------------------------
# The decision rule
# ----------------------------------------------------------------------------------


def decide_side(
    spec: StrategySpec,
    z: float,
    cost: float,
    y_hat: float = np.nan,
    lower: float = np.nan,
    upper: float = np.nan,
    accept_random: Optional[bool] = None,
    z_entry: float = 2.0,
) -> int:
    """Return ``LONG``, ``SHORT`` or ``FLAT`` for a **flat** pair at close t (spec 5.7).

    The z condition fixes the *direction* -- it is a mean-reversion bet, so a spread far
    below its mean is expected to rise, which is a long. The gate then decides whether
    that direction is worth taking:

    * **long** requires ``z <= -z_entry`` and ``L > C``: even the most pessimistic end of
      the interval clears the cost of the round trip.
    * **short** requires ``z >= z_entry`` and ``U < -C``: even the most optimistic end is
      below the negative buffer.

    Note the asymmetry is only apparent: for a short, a *profitable* move is a fall in
    the spread, so "the whole interval clears the buffer" means the whole interval sits
    below ``-C``.

    **The draft paper's eq. 16 has these signs reversed** (it pairs a long with
    ``U < -C``). The prototype code is correct and this implements the prototype.
    A signs-reversed gate would systematically take the trades it should refuse.
    """
    want_long = z <= -z_entry
    want_short = z >= z_entry
    if not (want_long or want_short):
        return FLAT

    if spec.gate == "z":
        return LONG if want_long else SHORT

    if spec.gate == "random":
        if accept_random is None:
            raise ValueError("the placebo gate needs an accept_random draw")
        if not accept_random:
            return FLAT
        return LONG if want_long else SHORT

    if spec.gate == "point":
        if not np.isfinite(y_hat):
            return FLAT
        if want_long:
            return LONG if y_hat > cost else FLAT
        return SHORT if y_hat < -cost else FLAT

    if spec.gate == "interval":
        # An infinite interval (too few calibration residuals) can never clear the
        # buffer, so insufficient data means abstain. That is deliberate, not an edge
        # case: see conformal.finite_sample_conformal_quantile.
        if not np.isfinite(lower) or not np.isfinite(upper):
            return FLAT
        if want_long:
            return LONG if lower > cost else FLAT
        return SHORT if upper < -cost else FLAT

    raise ValueError(f"unknown gate {spec.gate!r}")


def decide_weight(
    spec: StrategySpec,
    lower: float,
    upper: float,
    sigma_ds: float,
    horizon: int,
    regime: Optional[str] = None,
    risk_multiplier: Optional[Dict[str, float]] = None,
) -> float:
    """Position weight for an accepted signal (spec 5.8).

    ``unit`` sizing returns 1.0 for A0-A3 and the placebo. ``uncertainty`` sizing returns
    ``w_t = 1/(1+u_t)``, and A5 further multiplies by the regime's risk multiplier
    ``r(g_t)`` -- 1.0 in bull and sideways, 0.5 in bear, fixed a priori by spec 5.6 so it
    cannot be tuned to the results.

    An unknown regime label falls back to a multiplier of 1.0 rather than raising: a
    missing label should cost nothing, not halt a backtest.
    """
    if spec.sizing == "unit":
        w = 1.0
    elif spec.sizing == "uncertainty":
        w = position_weight(normalised_uncertainty(lower, upper, sigma_ds, horizon))
    else:
        raise ValueError(f"unknown sizing {spec.sizing!r}")

    if spec.regime_multiplier and regime is not None and risk_multiplier:
        w *= float(risk_multiplier.get(str(regime), 1.0))
    return float(np.clip(w, 0.0, 1.0))


def get(key: str) -> StrategySpec:
    """Look up a strategy by its config key, with a helpful error for a typo."""
    try:
        return STRATEGIES[key]
    except KeyError:
        raise KeyError(
            f"unknown strategy {key!r}; configured keys are {sorted(STRATEGIES)}"
        ) from None
