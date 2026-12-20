"""Conformal prediction intervals with delayed feedback (spec 5.5).

Three variants, added across two milestones:

* **C1 split** -- fixed miscoverage level ``alpha = 0.10`` (M3).
* **C2 ACI** -- adaptive conformal inference, Gibbs & Candes (2021), with the update
  delayed by ``h`` steps because the target matures only at ``t + h`` (M3).
* **C3 regime-conditional ACI** -- Mondrian conformal: residuals and a separate
  ``alpha_g`` per filtered regime, with a pooled fallback (M6).

The one idea that makes this module correct
-------------------------------------------
A forecast made at close ``t`` predicts ``s_{t+h} - s_t``, which **nobody knows until
close t+h**. So at decision time ``t`` the calibration set may contain only residuals
whose own target has already matured, i.e. residuals from forecast origins ``<= t - h``.
Getting this wrong is the single most likely way to fake a good result: including the
just-made residual would calibrate the interval using the answer it is about to predict.

Worked example with ``h = 5``. The forecast made on Monday 1 June targets the spread
change through Monday 8 June.

===========  ==========================  =====================================
decision t   newest usable forecast      why
===========  ==========================  =====================================
08 Jun       01 Jun                      its target is realised at today's close
09 Jun       02 Jun                      02 Jun matured overnight
10 Jun       03 Jun
===========  ==========================  =====================================

So on 8 June the calibration set ends at the 1 June origin; the forecasts of 2-5 June are
*made* but not yet *scorable*. ``ConformalState.observe`` is the only way a residual
enters the set, and the driver calls it exactly when a target matures.

Data structures
---------------
``collections.deque(maxlen=n)`` holds the rolling residuals. A deque with ``maxlen`` is
the natural fit: appending evicts the oldest element in O(1), which is precisely "the
latest n matured residuals". A list would need ``pop(0)`` (O(n)) or manual slicing, and a
NumPy array would need a reallocation or a hand-rolled ring buffer. The quantile step
converts to an array because ``np.partition`` needs one; that copy is O(n) on n = 126
elements, which is nothing next to a RandomForest prediction.

``alpha`` per regime lives in a ``dict[str, float]`` because regime names are runtime data
(produced by the state-naming step), not fields known when the code was written.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .config import Config

POOLED = "__pooled__"   # the key under which regime-free state is stored


# ----------------------------------------------------------------------------------
# The finite-sample quantile (prototype function, unchanged -- spec says so explicitly)
# ----------------------------------------------------------------------------------


def finite_sample_conformal_quantile(residuals, alpha: float) -> float:
    """The ``k``-th smallest residual with ``k = ceil((n + 1)(1 - alpha))``.

    Why ``n + 1`` and not ``n``: the conformal guarantee is about the rank of a *new*
    point among the ``n`` calibration points plus itself, so the relevant sample size is
    ``n + 1``. This is what makes split conformal exactly valid in finite samples
    (coverage >= 1 - alpha) under exchangeability, rather than only asymptotically.

    ``k > n`` means the requested level cannot be certified by ``n`` points at all --
    with n = 9 and alpha = 0.05, ``k = ceil(10 * 0.95) = 10 > 9``. Returning ``inf`` is
    the honest answer: an infinitely wide interval trivially covers, and downstream the
    gate will refuse to trade (an infinite interval can never clear the cost buffer).
    That is a *feature*: too little calibration data means abstain, not guess.

    ``np.partition`` is used rather than a full ``np.sort``: it is O(n) selection instead
    of O(n log n), since only the k-th order statistic is needed.
    """
    r = np.asarray(residuals, dtype="float64")
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0:
        return float("inf")
    a = float(np.clip(alpha, 1e-6, 1.0 - 1e-6))
    k = int(math.ceil((n + 1) * (1.0 - a)))
    if k > n:
        return float("inf")
    return float(np.partition(r, k - 1)[k - 1])


def interval(y_hat: float, q: float) -> Tuple[float, float]:
    """``[y_hat - q, y_hat + q]``. Symmetric because the score is ``|y - y_hat|``."""
    return (y_hat - q, y_hat + q)


# ----------------------------------------------------------------------------------
# Rolling state
# ----------------------------------------------------------------------------------


@dataclass
class ConformalState:
    """Rolling calibration state for one pair, for one conformal variant.

    Mutable by design: this object *is* the rolling state the spec exempts from the
    "everything is frozen inside a window" rule (5.1). Every other parameter is frozen;
    this one evolves, and the evolution is the method.

    Parameters
    ----------
    mode
        ``"split"`` (C1), ``"aci"`` (C2) or ``"regime_aci"`` (C3).
    """

    alpha_nominal: float = 0.10
    alpha_gate: float = 0.50
    cal_window: int = 126
    gamma: float = 0.01
    alpha_min: float = 0.02
    alpha_max: float = 0.40
    mode: str = "aci"
    n_min_regime: int = 30

    # Residual stores: one deque per group. For split/aci there is a single POOLED group.
    _residuals: Dict[str, Deque[float]] = field(default_factory=dict, repr=False)
    # Current alpha_t per group (C2/C3). For "split" this is never updated.
    _alpha: Dict[str, float] = field(default_factory=dict, repr=False)

    # Diagnostics the paper needs.
    n_updates: int = 0
    n_fallbacks: int = 0            # times C3 had to borrow the pooled set
    fallback_log: List[Tuple[str, int]] = field(default_factory=list, repr=False)

    @classmethod
    def from_config(cls, cfg: Config, mode: str) -> "ConformalState":
        c = cfg.conformal
        return cls(
            alpha_nominal=c.alpha, alpha_gate=c.alpha_gate, cal_window=c.cal_window,
            gamma=c.gamma, alpha_min=c.alpha_min, alpha_max=c.alpha_max, mode=mode,
            n_min_regime=c.n_min_regime,
        )

    # -- internals ----------------------------------------------------------------

    def _store(self, group: str) -> Deque[float]:
        """Fetch (creating on demand) the residual deque for a group."""
        if group not in self._residuals:
            self._residuals[group] = deque(maxlen=self.cal_window)
            self._alpha[group] = self.alpha_nominal
        return self._residuals[group]

    def _group_for(self, regime: Optional[str]) -> str:
        """Which residual store a regime maps to. C1/C2 ignore the regime entirely."""
        if self.mode == "regime_aci" and regime is not None:
            return str(regime)
        return POOLED

    # -- public API ---------------------------------------------------------------

    def seed(self, residuals: Iterable[float], regimes: Optional[Iterable[str]] = None) -> None:
        """Load the formation-window calibration block (spec 5.4).

        At the start of a trading window the calibration set is entirely made of
        residuals from the formation block -- the last 126 rows of F, predicted
        out-of-sample by the model trained on the earlier rows. Trading-window residuals
        then roll in as they mature and evict the oldest formation ones.
        """
        if regimes is None:
            store = self._store(POOLED)
            for r in residuals:
                if np.isfinite(r):
                    store.append(float(r))
            return
        for r, g in zip(residuals, regimes):
            if not np.isfinite(r):
                continue
            self._store(self._group_for(str(g))).append(float(r))
            if self.mode == "regime_aci":
                self._store(POOLED).append(float(r))   # pooled set always kept warm

    def gate_quantile(self, regime: Optional[str] = None) -> float:
        """The quantile at the **decision** level ``alpha_gate``, from the same residuals.

        The gate interval and the calibration interval are two readings of one calibrated
        residual distribution, not two models: identical residuals, identical ACI state,
        a different order statistic. So the gate inherits whatever calibration quality
        RQ1 measures, and no extra fitting or tuning happens here.

        The ACI adjustment is carried across multiplicatively rather than added. ACI
        tracks ``alpha_t`` around ``alpha_nominal``; when a run of misses pushes
        ``alpha_t`` to 0.08 the intervals should widen by the same *proportion* at every
        level, so the gate level moves to ``alpha_gate * (alpha_t / alpha_nominal)``.
        Adding the offset instead would widen a 50% interval by the same absolute amount
        as a 90% one, which is not what "the model is currently miscalibrated by x" means.
        """
        group = self._group_for(regime)
        store = self._residuals.get(group)
        if self.mode == "regime_aci" and (store is None or len(store) < self.n_min_regime):
            group = POOLED
            store = self._residuals.get(POOLED)
        if store is None or len(store) == 0:
            return float("inf")
        a_cal = self._alpha.get(group, self.alpha_nominal)
        scale = a_cal / self.alpha_nominal if self.alpha_nominal > 0 else 1.0
        a_gate = float(np.clip(self.alpha_gate * scale, 1e-6, 1.0 - 1e-6))
        return finite_sample_conformal_quantile(store, a_gate)

    def quantile(self, regime: Optional[str] = None) -> Tuple[float, str, bool]:
        """Return ``(q_t, group_used, did_fall_back)`` for the current state.

        C3's fallback rule (spec 5.5): if the current regime has fewer than
        ``n_min_regime`` residuals, use the pooled set instead **and log it**. Without
        the fallback, a freshly entered regime would have ``k > n``, giving ``q = inf``
        and an abstain-everything strategy for its first 30 days -- which would look like
        the method working when it is really the method having no data.
        """
        group = self._group_for(regime)
        store = self._residuals.get(group)
        fell_back = False
        if self.mode == "regime_aci" and (store is None or len(store) < self.n_min_regime):
            self.n_fallbacks += 1
            self.fallback_log.append((group, 0 if store is None else len(store)))
            fell_back = True
            group = POOLED
            store = self._residuals.get(POOLED)
        if store is None or len(store) == 0:
            return float("inf"), group, fell_back
        a = self._alpha.get(group, self.alpha_nominal)
        return finite_sample_conformal_quantile(store, a), group, fell_back

    def predict_interval(
        self, y_hat: float, regime: Optional[str] = None
    ) -> Tuple[float, float, float, str, bool]:
        """``(lower, upper, q, group, fell_back)`` for a point forecast."""
        q, group, fb = self.quantile(regime)
        lo, hi = interval(y_hat, q)
        return lo, hi, q, group, fb

    def observe(
        self,
        y_true: float,
        y_hat: float,
        covered: Optional[bool] = None,
        regime: Optional[str] = None,
    ) -> None:
        """Register one **matured** forecast: add its residual and run the ACI update.

        ``regime`` must be the regime at the forecast's **origin** (time ``t - h``), not
        the regime now (spec 5.5: "each residual is tagged with the filtered regime label
        g at its forecast origin"). Tagging by the current regime would attribute a
        residual to a regime that did not generate it.

        ``covered`` is whether the realised target fell inside the interval that was
        actually issued at the origin. The caller supplies it because only the caller
        remembers that interval; recomputing it here from today's quantile would use a
        calibration set from the future of that forecast.

        The ACI update (Gibbs & Candes 2021) is
        ``alpha_{t+1} = clip(alpha_t + gamma * (alpha - err), alpha_min, alpha_max)``
        with ``err = 1{miscovered}``. Read it as a thermostat: each miss (err = 1) pushes
        alpha down by ``gamma * (1 - alpha)``, which *widens* later intervals; each hit
        nudges alpha up by ``gamma * alpha``, tightening them. At the fixed point the
        empirical miss rate equals ``alpha``. The clip bounds stop a run of misses
        driving alpha to 0 (infinitely wide, never trade) or a calm spell driving it to 1.
        """
        if not np.isfinite(y_true) or not np.isfinite(y_hat):
            return
        residual = abs(float(y_true) - float(y_hat))
        group = self._group_for(regime)
        self._store(group).append(residual)
        if self.mode == "regime_aci":
            self._store(POOLED).append(residual)

        self.n_updates += 1
        if self.mode == "split" or covered is None:
            return      # C1 never adapts; alpha stays at the nominal level

        err = 0.0 if covered else 1.0
        a = self._alpha.get(group, self.alpha_nominal)
        a_new = a + self.gamma * (self.alpha_nominal - err)
        self._alpha[group] = float(np.clip(a_new, self.alpha_min, self.alpha_max))

    # -- introspection for diagnostics --------------------------------------------

    def alpha_now(self, regime: Optional[str] = None) -> float:
        return self._alpha.get(self._group_for(regime), self.alpha_nominal)

    def n_residuals(self, regime: Optional[str] = None) -> int:
        store = self._residuals.get(self._group_for(regime))
        return 0 if store is None else len(store)

    def groups(self) -> List[str]:
        return sorted(self._residuals)


# ----------------------------------------------------------------------------------
# Maturity bookkeeping
# ----------------------------------------------------------------------------------


@dataclass
class PendingForecast:
    """One issued-but-not-yet-scorable forecast.

    Fields are exactly what ``observe`` needs later, captured at the origin: the interval
    as issued, the point forecast, and the regime at the origin. Keeping the issued
    interval is what makes the coverage indicator honest.
    """

    origin_pos: int          # integer row position of the forecast origin
    mature_pos: int          # origin_pos + h: when the target becomes known
    y_hat: float
    lower: float
    upper: float
    regime: Optional[str]


class MaturityQueue:
    """FIFO of pending forecasts, released when their target matures.

    A ``deque`` used as a queue: forecasts are issued in time order and mature in the
    same order (``mature_pos = origin_pos + h`` is monotone in ``origin_pos``), so
    ``popleft`` on the head is always the next to mature -- no heap or sort needed.
    """

    def __init__(self) -> None:
        self._q: Deque[PendingForecast] = deque()

    def __len__(self) -> int:
        return len(self._q)

    def push(self, pf: PendingForecast) -> None:
        self._q.append(pf)

    def pop_matured(self, now_pos: int) -> List[PendingForecast]:
        """Every pending forecast whose target is known at row ``now_pos``."""
        out: List[PendingForecast] = []
        while self._q and self._q[0].mature_pos <= now_pos:
            out.append(self._q.popleft())
        return out


def covered(y_true: float, lower: float, upper: float) -> bool:
    """Coverage indicator ``1{y in [L, U]}``, closed interval."""
    return bool(lower <= y_true <= upper)


def interval_score(y_true: float, lower: float, upper: float, alpha: float) -> float:
    """Winkler / interval score (as in the prototype), lower is better.

    ``(U - L) + (2/alpha) * max(0, L - y) + (2/alpha) * max(0, y - U)``: width plus a
    penalty for each miss, scaled so that a method cannot win by being trivially wide or
    trivially narrow. It is the proper scoring rule for interval forecasts, which is why
    the spec reports it alongside PICP and MPIW -- PICP alone is gameable by predicting
    ``(-inf, inf)``.
    """
    if not np.isfinite(lower) or not np.isfinite(upper):
        return float("inf")
    width = upper - lower
    penalty = 0.0
    if y_true < lower:
        penalty += (2.0 / alpha) * (lower - y_true)
    elif y_true > upper:
        penalty += (2.0 / alpha) * (y_true - upper)
    return float(width + penalty)
