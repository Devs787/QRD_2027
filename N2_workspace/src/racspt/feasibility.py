"""Feasibility condition for conformal selective trading (M7b).

This module answers one question with a formula instead of an experiment:

    How much forecast skill does the conformal gate NEED before it can possibly
    add value?

It is diagnostic, post-hoc analysis. It does not touch the walk-forward protocol and
is not used by any strategy, so it cannot influence a reported return. Written AFTER
the RQ0 null was established -- in the paper it is theory that explains the observed
results, never a pre-registered prediction.

The argument in five steps
--------------------------
1. The gate (spec 5.7) takes a trade only when the interval clears zero by more than
   the cost buffer. For a symmetric interval ``[yhat - q, yhat + q]`` that is

       |yhat| > q + C.                                                        (1)

2. The conformal half-width ``q`` is a quantile of absolute residuals. For residuals
   with scale ``sigma_e`` it behaves like

       q ~= z * sigma_e,     z = Phi^{-1}(1 - alpha/2).                       (2)

   We invert this to RECOVER sigma_e from the realised q, rather than assuming a
   volatility: ``sigma_e = q / z``. This keeps the calculation anchored to measured
   interval widths.

3. Write the barrier in units of the residual scale:

       tau = (q + C) / sigma_e  =  z + C / sigma_e.                           (3)

   So the barrier is the conformal width (z ~= 1.645 at alpha = 0.10) PLUS a cost
   term. Which of the two dominates is an empirical question, answered by `tau_terms`.

4. A forecast with correlation rho against the target has its own scale
   ``sigma_yhat ~= rho * sigma_y``, and ``R^2 = rho^2``. Expressed in residual-scale
   units a forecast draw of kappa of its own standard deviations reaches

       |yhat| / sigma_e ~= kappa * sqrt(R^2) / sqrt(1 - R^2).                 (4)

   The ``sqrt(1 - R^2)`` is there because the residual scale shrinks as skill rises.
   For the small R^2 relevant here it is ~1, but we keep it so the formula stays
   correct at high skill too.

5. Setting (4) >= tau and solving for R^2 gives the required skill

       R^2_req = tau^2 / (kappa^2 + tau^2).                                   (5)

   The bounded form (always in [0, 1)) comes from keeping the ``sqrt(1 - R^2)`` term;
   dropping it would give the unbounded ``(tau/kappa)^2``.

``kappa`` is a reporting choice, not a free parameter to tune: it states how extreme a
forecast you are willing to rely on. kappa = 2 means "a 2-sigma forecast must clear the
bar", kappa = 3 is a more generous 3-sigma forecast. We report both so no single choice
carries the argument.

Why these data structures
-------------------------
* ``TauTerms`` and ``FeasibilityRow`` are **frozen dataclasses**: one immutable record
  per market with named fields. A dict would not catch a typo in a key, and a tuple
  would lose the names; these rows are assembled once and only ever read.
* ``feasibility_table`` returns a **DataFrame** because the output is a rectangular
  table that goes straight into a paper table and a plot, and pandas gives us ordered
  columns and `.to_markdown()` for free.
* Per-event quantities stay as **numpy arrays** throughout. They are fixed-length
  numeric vectors of identical length that we only ever reduce (mean) or transform
  elementwise, which is exactly numpy's case; a list of floats would cost a Python
  loop per event for no benefit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "half_width_multiplier",
    "TauTerms",
    "tau_terms",
    "required_r2",
    "acceptance_probability",
    "FeasibilityRow",
    "feasibility_table",
]


def half_width_multiplier(alpha: float) -> float:
    """``z = Phi^{-1}(1 - alpha/2)``, the Gaussian two-sided half-width multiplier.

    At the spec's alpha = 0.10 this is 1.6449. It is the entire reason the barrier
    exists: demanding 90% confidence costs you 1.645 residual standard deviations
    before costs are considered at all.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return float(norm.ppf(1.0 - alpha / 2.0))


@dataclass(frozen=True)
class TauTerms:
    """The barrier tau split into the two parts that make it up (eq. 3)."""

    tau: float            # total barrier, in residual-scale units
    width_term: float     # contribution of the conformal width (= z)
    cost_term: float      # contribution of the cost buffer (= C / sigma_e)
    sigma_e: float        # residual scale implied by the realised half-widths
    half_width: float     # mean realised q
    cost: float           # mean realised C

    @property
    def cost_share(self) -> float:
        """Fraction of the barrier attributable to trading costs."""
        return self.cost_term / self.tau if self.tau else float("nan")


def tau_terms(half_widths: np.ndarray, costs: np.ndarray, alpha: float) -> TauTerms:
    """Decompose the acceptance barrier for one market.

    Parameters
    ----------
    half_widths : array of ``(upper - lower) / 2`` per gate-ruled event.
    costs       : array of the cost buffer per event (same length, same order).
    alpha       : the conformal level the intervals were built at.

    The mean is taken over events AFTER forming the per-event ratio, so a market with
    heterogeneous volatility is not summarised by a ratio of means (which would be
    biased by Jensen's inequality).
    """
    q = np.asarray(half_widths, dtype="float64")
    c = np.asarray(costs, dtype="float64")
    if q.shape != c.shape:
        raise ValueError(f"half_widths {q.shape} and costs {c.shape} must align")
    if q.size == 0:
        raise ValueError("no events supplied")

    z = half_width_multiplier(alpha)
    sigma_e = q / z                       # invert eq. 2 per event
    tau_per_event = (q + c) / sigma_e     # eq. 3 per event
    cost_per_event = c / sigma_e

    return TauTerms(
        tau=float(np.mean(tau_per_event)),
        width_term=z,
        cost_term=float(np.mean(cost_per_event)),
        sigma_e=float(np.mean(sigma_e)),
        half_width=float(np.mean(q)),
        cost=float(np.mean(c)),
    )


def required_r2(tau: float, kappa: float) -> float:
    """Minimum R^2 for a kappa-sigma forecast to clear the barrier (eq. 5).

    Returns a value in [0, 1). Monotone increasing in ``tau`` (a higher bar needs more
    skill) and decreasing in ``kappa`` (relying on rarer forecasts needs less skill).
    """
    if kappa <= 0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    if tau < 0:
        raise ValueError(f"tau must be non-negative, got {tau}")
    return float(tau**2 / (kappa**2 + tau**2))


def acceptance_probability(tau: float, r2: float) -> float:
    """Share of events a gate SHOULD accept at skill ``r2``, if acceptance were
    driven by forecast skill alone.

    The forecast in residual-scale units is Gaussian with scale
    ``sqrt(r2 / (1 - r2))`` (eq. 4 with kappa ~ N(0,1)), so acceptance is the
    two-tailed mass beyond ``tau``.

    This is the module's sharp test. If the OBSERVED acceptance rate greatly exceeds
    this number, acceptance cannot be coming from skill -- it must come from
    cross-sectional variation in sigma, i.e. the gate is acting as a volatility
    filter.
    """
    if not 0.0 <= r2 < 1.0:
        raise ValueError(f"r2 must be in [0, 1), got {r2}")
    if r2 == 0.0:
        return 0.0
    scale = np.sqrt(r2 / (1.0 - r2))
    return float(2.0 * norm.sf(tau / scale))


@dataclass(frozen=True)
class FeasibilityRow:
    """One market's feasibility verdict."""

    market: str
    n_events: int
    sigma_e: float
    half_width: float
    cost: float
    tau: float
    cost_share: float
    r2_req_k2: float
    r2_req_k3: float
    r2_attainable: float
    shortfall_k3: float          # r2_req_k3 / r2_attainable
    p_accept_predicted: float    # at r2_attainable, from skill alone
    p_accept_observed: float


def feasibility_table(
    per_market: dict,
    alpha: float,
    r2_attainable: float,
    kappas: tuple = (2.0, 3.0),
) -> pd.DataFrame:
    """Build the feasibility table across markets.

    ``per_market`` maps market name -> dict with keys ``half_widths``, ``costs``,
    ``accepted`` (boolean array over the same gate-ruled events). A dict of dicts is
    the right input here because the caller assembles markets one at a time and we
    need to preserve insertion order for the table; the values are heterogeneous
    arrays, which rules out a single ndarray.
    """
    if len(kappas) != 2:
        raise ValueError("expected exactly two kappa values to report")

    rows = []
    for market, d in per_market.items():
        t = tau_terms(d["half_widths"], d["costs"], alpha)
        accepted = np.asarray(d["accepted"], dtype="bool")
        r2_k3 = required_r2(t.tau, kappas[1])
        rows.append(
            FeasibilityRow(
                market=market,
                n_events=int(accepted.size),
                sigma_e=t.sigma_e,
                half_width=t.half_width,
                cost=t.cost,
                tau=t.tau,
                cost_share=t.cost_share,
                r2_req_k2=required_r2(t.tau, kappas[0]),
                r2_req_k3=r2_k3,
                r2_attainable=r2_attainable,
                shortfall_k3=r2_k3 / r2_attainable if r2_attainable > 0 else float("inf"),
                p_accept_predicted=acceptance_probability(t.tau, r2_attainable),
                p_accept_observed=float(accepted.mean()),
            )
        )
    return pd.DataFrame([r.__dict__ for r in rows])
