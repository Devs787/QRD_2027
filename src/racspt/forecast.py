"""The spread-change forecaster: one model per pair per window (spec 5.4).

Ported from ``make_rf`` plus the training half of ``walk_forward_conformal``.

The training layout, and why it is this and nothing else
-------------------------------------------------------
A formation window F has 504 rows. They are split **in time order** (never shuffled --
these are overlapping time series, and a random split would put a row's near-duplicate
neighbours on both sides of the split):

    |<----- train: 368 rows ----->|<- gap:5 ->|<- calibrate: 126 ->|<- drop:5 ->|
    row 0                      367   368..372    373 ...........498   499..503

* **train** = ``F - T - 2h`` = 504 - 126 - 10 = 368 rows (T = ``windows.trading_days``,
  the calibration block size of spec 5.4). Only these rows have
  targets that mature inside F, so training uses no information from the trading window.
* **gap** = ``h`` = 5 rows, discarded. Without it, the last training row's target
  (``s_{t+5} - s_t``) would overlap the first calibration rows, so the "out-of-sample"
  calibration residuals would be partly in-sample. This is the subtle leak that makes
  conformal intervals look better calibrated than they are.
* **calibrate** = 126 rows ending ``h`` rows before the end of F, predicted by the
  already-trained model. Their residuals seed the conformal state at the start of the
  trading window (spec 5.5).
* **drop** = the final ``h`` rows of F. This is a correction to the spec's arithmetic.
  Spec 5.4 says the calibration block is "the last 126 rows of F", but row 503's target
  is ``s_508 - s_503`` and row 508 lies in the **trading** window: the last ``h``
  calibration residuals would be computed from prices that did not exist at the end of F.
  The repo's no-look-ahead test (``test_no_lookahead_future_prices_cannot_change_past
  _forecasts``) fails on the literal reading, by about 2.5% on ``q`` for the first
  trading day. Spec 5.4's own words -- "only rows whose targets mature inside F" -- and
  the maturity rule of 5.5 both say those rows are not yet scorable, so the block is
  shifted ``h`` rows earlier. The calibration set keeps its full size of 126; the cost is
  5 training rows.

The model is **fitted once per pair per window and never refitted inside the trading
window**. That is a methodological requirement, not a shortcut: every calibration
residual must come from the same function, or the residual stream is not even
approximately exchangeable and the conformal guarantee loses its last foothold.

Why a scikit-learn ``Pipeline`` for Ridge but a bare estimator for the forest: Ridge is
scale-sensitive, so it needs standardisation, and the scaler **must** be fitted on the
training rows only -- a ``Pipeline`` enforces that automatically inside ``fit``, whereas a
hand-rolled scaler is one of the easiest places to leak the calibration block's mean and
variance backwards. Trees are scale-invariant, so the forest needs no scaler.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .features import FEATURE_COLUMNS, feature_matrix

LOG = logging.getLogger(__name__)


def make_model(cfg: Config):
    """Build the forecaster named by ``cfg.model.type``.

    ``random_state`` always comes from ``cfg.seed`` (spec rule 4), so a rerun of the same
    config reproduces the same forest bit for bit. ``n_jobs=-1`` parallelises across
    trees; it does not affect the fitted result, only the wall clock.
    """
    m = cfg.model
    if m.type == "rf":
        return RandomForestRegressor(
            n_estimators=m.n_estimators,
            max_depth=m.max_depth,
            min_samples_leaf=m.min_samples_leaf,
            max_features=m.max_features,
            random_state=cfg.seed,
            n_jobs=-1,
        )
    if m.type == "ridge":
        # The scaler is INSIDE the pipeline so `fit` only ever sees training rows.
        return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=m.alpha))])
    if m.type == "ols_z":
        # Two parameters: intercept and slope on the z-score alone. See the note on
        # OlsZ below for why so small a model is the right one here.
        return OlsZ()
    raise ValueError(f"unknown model.type {m.type!r} (expected 'rf', 'ridge' or 'ols_z')")


class OlsZ:
    """``E[s_{t+h} - s_t] = a + b * z_t`` -- a two-parameter mean-reversion forecaster.

    Why this exists, and why it beats a 250-tree forest here. The predictable part of the
    h-day spread change is tiny: an out-of-sample regression of the change on ``z_t``
    gives R2 = 0.005 at h = 21 (t = -6.2 in India, -4.9 in the US) and R2 = 0.0006 at
    h = 5. A RandomForest with 13 features on ~340 training rows cannot express
    *only* that much signal -- it emits predictions with ``var(y_hat)/var(y) ~ 0.55``
    that are uncorrelated with the target, so its out-of-sample R2 is **-0.55**. The
    forecast error is dominated by forecast *variance*, not by missing signal.

    A model with two parameters cannot overfit 340 rows, so its prediction variance stays
    proportional to the signal it actually found. It is also the maximum-likelihood
    forecast under the Ornstein-Uhlenbeck model that pair selection already assumes:
    if the spread reverts with half-life HL, then
    ``E[s_{t+h} - s_t] = -(1 - 2^{-h/HL}) * (s_t - mu)``, which is linear in the
    deviation, and ``z_t`` is that deviation in units of its rolling standard deviation.

    Implements the minimal sklearn estimator interface (``fit``, ``predict``, ``score``)
    so it drops into the same code path as the forest.
    """

    #: index of ``zscore`` inside FEATURE_COLUMNS, resolved once at construction
    def __init__(self) -> None:
        self._z_index = list(FEATURE_COLUMNS).index("zscore")
        self._lm = LinearRegression()

    def _z(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype="float64")[:, [self._z_index]]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OlsZ":
        self._lm.fit(self._z(X), np.asarray(y, dtype="float64"))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._lm.predict(self._z(X)), dtype="float64")

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(self._lm.score(self._z(X), np.asarray(y, dtype="float64")))

    @property
    def coef_(self) -> float:
        return float(self._lm.coef_[0])

    @property
    def intercept_(self) -> float:
        return float(self._lm.intercept_)


@dataclass
class TrainSplit:
    """Integer row positions of the three blocks of a formation window.

    Positions, not dates or boolean masks: they are what ``iloc`` takes, they make the
    arithmetic above auditable in one glance, and a position can be compared to the
    window boundaries to prove no training row reaches past them.
    """

    train_lo: int
    train_hi: int        # exclusive
    gap_lo: int
    gap_hi: int          # exclusive
    cal_lo: int
    cal_hi: int          # exclusive

    @property
    def n_train(self) -> int:
        return self.train_hi - self.train_lo

    @property
    def n_cal(self) -> int:
        return self.cal_hi - self.cal_lo


def make_train_split(n_formation_rows: int, cfg: Config) -> TrainSplit:
    """Compute the train / gap / calibration split for ``n_formation_rows`` rows.

    The block ends ``h`` rows before the end of the formation window so that every
    calibration target has matured inside F (see the module docstring).

    ``n_formation_rows`` can be fewer than ``formation_days`` if a pair lost rows to
    feature warm-up despite the pre-window history (e.g. a late-listed stock). The split
    then shrinks the *training* block and keeps the calibration block at full size,
    because a short calibration set directly weakens the conformal quantile
    (``k > n`` gives infinite intervals), whereas a slightly smaller training set only
    makes the point forecast a little worse.
    """
    h = cfg.features.horizon
    # The calibration BLOCK is the last T = windows.trading_days scorable rows of F
    # (spec 5.4: "the last 126 rows of F"). It is deliberately NOT conformal.cal_window:
    # spec 5.5 makes cal_window the size of the ROLLING set of matured residuals, seeded
    # from this block. Tying the two (as an earlier version did) made a cal_window
    # sensitivity arm also change the number of training rows, i.e. the forecaster, so
    # RQ4.2 could not isolate the calibration window. With them separate, cal_window=63
    # keeps the latest 63 block residuals and cal_window=252 starts at 126 and grows as
    # trading residuals mature; the model is identical across arms.
    n_cal = cfg.windows.trading_days
    if n_formation_rows < n_cal + 2 * h + 30:
        raise ValueError(
            f"formation block has {n_formation_rows} usable rows; need at least "
            f"{n_cal + 2 * h + 30} (calibration block {n_cal} + gap {h} + maturity "
            f"margin {h} + 30 training rows)"
        )
    # Shifted h rows back from the end of F: the last h rows' targets reach into the
    # trading window and are therefore not yet knowable.
    cal_hi = n_formation_rows - h
    cal_lo = cal_hi - n_cal
    gap_hi = cal_lo
    gap_lo = gap_hi - h
    return TrainSplit(train_lo=0, train_hi=gap_lo, gap_lo=gap_lo, gap_hi=gap_hi,
                      cal_lo=cal_lo, cal_hi=cal_hi)


@dataclass
class FittedPairModel:
    """A trained model plus the calibration residuals it produced.

    Bundled together because they are inseparable: a residual only means anything with
    respect to the model that generated it, and the conformal state must be seeded from
    residuals of *this* model (spec 5.4). Returning them as two values would let a caller
    pair a model with someone else's residuals.
    """

    model: object
    split: TrainSplit
    feature_names: List[str]
    cal_residuals: np.ndarray            # |y - y_hat| on the calibration block
    cal_y_true: np.ndarray
    cal_y_hat: np.ndarray
    cal_dates: pd.DatetimeIndex
    cal_regimes: Optional[np.ndarray]    # regime at each calibration row (C3 tagging)
    train_r2: float
    cal_mae: float
    n_dropped_immature: int = 0
    shrink: float = 1.0          # calibration-block rescale; 1.0 = none

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Point forecasts, with the calibration-block rescale already applied.

        Applying it here rather than at the call sites means the conformal residuals,
        the gate and the sizing all see the same, single definition of "the forecast".
        """
        return self.shrink * np.asarray(self.model.predict(X), dtype="float64")


def fit_pair_model(
    formation_frame: pd.DataFrame,
    cfg: Config,
    use_regime: bool = False,
    label: str = "",
) -> FittedPairModel:
    """Train one pair's model on one formation window and calibrate it.

    ``formation_frame`` must contain **only** formation-window rows (already restricted by
    the caller). Rows whose target is NaN -- the last ``h`` rows, whose target reaches
    past the window -- are dropped from both the training and calibration blocks, which is
    the "only rows whose targets mature inside F" clause of spec 5.4.
    """
    X_all, names = feature_matrix(formation_frame, use_regime=use_regime)
    y_all = formation_frame["target"].to_numpy(dtype="float64")
    dates = formation_frame.index

    split = make_train_split(len(formation_frame), cfg)

    def block(lo: int, hi: int):
        X, y = X_all[lo:hi], y_all[lo:hi]
        ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        return X[ok], y[ok], dates[lo:hi][ok], ok

    X_tr, y_tr, _, ok_tr = block(split.train_lo, split.train_hi)
    X_ca, y_ca, d_ca, ok_ca = block(split.cal_lo, split.cal_hi)

    if len(y_tr) < 30:
        raise ValueError(f"{label}: only {len(y_tr)} usable training rows")

    model = make_model(cfg)
    model.fit(X_tr, y_tr)

    y_hat_ca_raw = np.asarray(model.predict(X_ca), dtype="float64")

    # ---- optional variance rescale, learned on the calibration block ----------------
    # lambda = cov(y, y_hat) / var(y_hat) is the least-squares rescale of the forecast.
    # It is estimated on the calibration block -- formation rows the model was NOT fitted
    # on -- so no trading-window information is used. Clipped to [0, 1]: a negative
    # lambda would mean the forecast is anti-predictive and the honest response is to
    # emit zero, not to flip its sign on the strength of 126 points.
    shrink = 1.0
    if getattr(cfg.model, "shrink", False):
        var_hat = float(np.var(y_hat_ca_raw))
        if var_hat > 1e-18 and len(y_ca) > 10:
            lam = float(np.cov(y_ca, y_hat_ca_raw)[0, 1] / var_hat)
            shrink = float(np.clip(lam, 0.0, 1.0))
        else:
            shrink = 0.0

    y_hat_ca = shrink * y_hat_ca_raw
    # Residuals are computed from the SHRUNK forecast, because that is the forecast the
    # intervals are built around and the gate will act on.
    residuals = np.abs(y_ca - y_hat_ca)

    regimes = None
    if "regime_label" in formation_frame.columns:
        regimes = formation_frame["regime_label"].to_numpy()[split.cal_lo : split.cal_hi][ok_ca]

    train_r2 = float(model.score(X_tr, y_tr))
    LOG.debug("%s: train=%d cal=%d train_R2=%.3f cal_MAE=%.5f",
              label, len(y_tr), len(y_ca), train_r2, float(residuals.mean()))

    return FittedPairModel(
        model=model, split=split, feature_names=names,
        cal_residuals=residuals, cal_y_true=y_ca, cal_y_hat=y_hat_ca,
        cal_dates=pd.DatetimeIndex(d_ca), cal_regimes=regimes,
        train_r2=train_r2, cal_mae=float(residuals.mean()),
        n_dropped_immature=int((~ok_tr).sum() + (~ok_ca).sum()),
        shrink=shrink,
    )
