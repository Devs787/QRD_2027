"""Market-regime detection with a Gaussian HMM and a **filtered** forward recursion (spec 5.6).

Why this module exists at all: the risk multiplier ``r(g_t)`` and the Mondrian
(regime-conditional) conformal calibration C3 both need to know which market state we are
in *at time t, using only data up to t*.

The one thing that must not be got wrong
----------------------------------------
``hmmlearn``'s ``model.predict()`` runs **Viterbi**, which finds the single most likely
state *sequence* given the **entire** observation series -- including the future. Using it
would let tomorrow's crash relabel today as "bear", and every backtest built on those
labels would be fiction. The spec forbids it outright (5.6), so this module implements the
forward recursion by hand:

    alpha_t(g) ~ N(o_t | mu_g, Sigma_g) * sum_g' alpha_{t-1}(g') * A[g', g]

normalised at each step, with the label being ``argmax_g alpha_t(g)``. That quantity
depends only on ``o_1 .. o_t``. The test
``test_filtered_labels_do_not_change_when_the_future_changes`` is what keeps it honest.

The arithmetic is done in **log space** with a log-sum-exp reduction. A plain product of
Gaussian densities over 500+ days underflows float64 to exactly zero within a few hundred
steps, at which point the normalisation divides 0 by 0 and every label becomes garbage.

Data structures
---------------
Observations are an ``(n, 2)`` float64 array -- ``hmmlearn`` wants exactly that, and the
forward recursion is a sequence of small matrix operations over it. The fitted parameters
come back as arrays (``startprob_``, ``transmat_``, ``means_``, ``covars_``) and are used
as such. The state **names** live in a ``dict[int, str]`` because the mapping from HMM
state index to "bear"/"sideways"/"bull" is decided at runtime by sorting on the fitted
means, and the names are what the config's ``risk_multiplier`` is keyed by.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Config

LOG = logging.getLogger(__name__)

#: Canonical regime names, ordered from worst to best mean return. The order matters:
#: state naming sorts the fitted means and zips against this tuple.
REGIME_NAMES: Tuple[str, ...] = ("bear", "sideways", "bull")


def build_observations(
    index: pd.Series, vol_window: int = 20
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """``o_t = [daily log return, log volatility, rolling mean return]`` (spec 5.6).

    Three features, chosen so the HMM can separate calm from turbulent periods as well as
    up from down. ``ln`` of the volatility rather than the volatility itself because
    volatility is right-skewed and roughly log-normal; a Gaussian emission on the raw
    value would be badly misspecified.

    Returns the observations and the dates they correspond to (the first
    ``vol_window`` rows are dropped for want of a full volatility window).
    """
    r = np.log(index.astype("float64")).diff()
    vol = r.rolling(vol_window, min_periods=vol_window).std()
    df = pd.DataFrame({"ret": r, "logvol": np.log(vol.replace(0.0, np.nan)), "trend": r.rolling(vol_window).mean()}).dropna()
    return df.to_numpy(dtype="float64"), pd.DatetimeIndex(df.index)


@dataclass
class FittedRegimeModel:
    """A fitted HMM plus everything needed to filter forward and name states.

    ``mean``/``std`` are the standardisation constants computed on the **formation
    window only** (spec 5.6). They are stored because the trading window must be
    standardised with the same constants -- recomputing them on trading data would be a
    subtle normalisation leak, the kind rule 3 is aimed at.
    """

    model: object
    mean: np.ndarray
    std: np.ndarray
    names: Dict[int, str]           # HMM state index -> "bear" / "sideways" / "bull"
    state_stats: pd.DataFrame       # per-state mean return and volatility, for the paper

    def standardise(self, obs: np.ndarray) -> np.ndarray:
        return (obs - self.mean) / self.std


def diag_variances(model) -> np.ndarray:
    """Per-state diagonal variances as ``(n_states, n_features)``.

    ``hmmlearn`` returns ``covars_`` as full ``(k, d, d)`` matrices even when
    ``covariance_type="diag"`` -- the off-diagonals are simply zero. Reshaping to
    ``(k, -1)`` therefore yields ``(k, d*d)`` and silently broadcasts wrongly against a
    ``(n, k, d)`` array. Taking the explicit diagonal is the fix.
    """
    cov = np.asarray(model.covars_)
    if cov.ndim == 3:
        cov = np.diagonal(cov, axis1=1, axis2=2)
    return np.asarray(cov, dtype="float64")


def _log_gaussian_diag(obs: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """Log density of each observation under each state, for diagonal covariances.

    Returns ``(n, n_states)``. Written out rather than looped through scipy because it is
    called once per fit and the vectorised form is three lines.
    """
    # (n, 1, d) - (1, k, d) -> (n, k, d)
    diff = obs[:, None, :] - means[None, :, :]
    quad = np.sum(diff**2 / variances[None, :, :], axis=2)
    logdet = np.sum(np.log(variances), axis=1)          # (k,)
    d = obs.shape[1]
    return -0.5 * (quad + logdet + d * np.log(2.0 * np.pi))


def forward_filter(
    obs: np.ndarray,
    startprob: np.ndarray,
    transmat: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    """Filtered state posteriors ``p(g_t | o_1..o_t)``, shape ``(n, n_states)``.

    The spec's ~20 lines, in log space:

        log a_t(g) = log N(o_t | mu_g, S_g) + logsumexp_g'[ log a_{t-1}(g') + log A[g',g] ]

    then normalise so each row sums to 1. **Only past and present observations enter**,
    which is the whole point -- contrast ``model.predict()``, which maximises over the
    entire sequence and therefore uses the future.
    """
    n, k = obs.shape[0], transmat.shape[0]
    logB = _log_gaussian_diag(obs, means, variances)           # (n, k)
    logA = np.log(np.clip(transmat, 1e-300, None))
    log_alpha = np.empty((n, k), dtype="float64")

    log_alpha[0] = np.log(np.clip(startprob, 1e-300, None)) + logB[0]
    log_alpha[0] -= _logsumexp(log_alpha[0])
    for t in range(1, n):
        # predict: log sum_g' alpha_{t-1}(g') A[g', g]
        pred = _logsumexp_axis(log_alpha[t - 1][:, None] + logA, axis=0)
        log_alpha[t] = pred + logB[t]
        log_alpha[t] -= _logsumexp(log_alpha[t])               # normalise each step
    return np.exp(log_alpha)


def _logsumexp(v: np.ndarray) -> float:
    m = float(np.max(v))
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(v - m))))


def _logsumexp_axis(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def fit_regime_model(
    index: pd.Series, cfg: Config, formation_dates: pd.DatetimeIndex
) -> FittedRegimeModel:
    """Fit a GaussianHMM on the **formation window only** and name its states.

    State naming (spec 5.6): sort states by the mean of the *return* feature; lowest is
    bear, highest is bull, middle is sideways. The spec also asks us to report the state
    means and volatilities per window, because in practice states often separate by
    volatility more than by direction -- and if they do, "bear" is really "turbulent",
    which the paper must say rather than imply.
    """
    from hmmlearn.hmm import GaussianHMM

    obs_all, dates_all = build_observations(index, cfg.regime.vol_window)
    mask = dates_all.isin(formation_dates)
    obs = obs_all[mask]
    if len(obs) < 50:
        raise ValueError(f"only {len(obs)} formation observations for the HMM")

    mean = obs.mean(axis=0)
    std = obs.std(axis=0, ddof=1)
    std = np.where(std > 1e-12, std, 1.0)
    z = (obs - mean) / std

    # Sticky transition prior: a Dirichlet concentration with a heavy diagonal, so the
    # fit prefers states that persist. Without it the fitted self-transition is 0.47-0.65
    # and labels flip on ~45% of days, which is not a "regime" in any usable sense. The
    # prior is a property of the FIT, which happens on formation data only, so it adds no
    # look-ahead. Set regime.sticky_prior = 0 to recover spec 5.6's uniform default.
    kwargs = {}
    sticky = float(getattr(cfg.regime, "sticky_prior", 0.0))
    if sticky > 0.0:
        k = cfg.regime.n_states
        kwargs["transmat_prior"] = np.ones((k, k)) + np.eye(k) * sticky

    model = GaussianHMM(
        n_components=cfg.regime.n_states,
        covariance_type="diag",
        n_iter=cfg.regime.n_iter,
        random_state=cfg.seed,
        **kwargs,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(z)

    # Name states by the mean of the standardised RETURN feature (column 0).
    order = np.argsort(model.means_[:, 0])
    names = {int(s): REGIME_NAMES[i] for i, s in enumerate(order)}

    # Report in ORIGINAL units, not standardised, so the paper can quote them.
    stats = []
    for s in range(cfg.regime.n_states):
        mu = model.means_[s] * std + mean
        stats.append({
            "state": s, "name": names[int(s)],
            "mean_daily_return": float(mu[0]),
            "ann_return": float(mu[0] * 252),
            "realised_vol_ann": float(np.exp(mu[1]) * np.sqrt(252)),
            "persistence": float(model.transmat_[s, s]),
        })
    return FittedRegimeModel(model=model, mean=mean, std=std, names=names,
                             state_stats=pd.DataFrame(stats))


def filtered_labels(
    index: pd.Series, fitted: FittedRegimeModel, cfg: Config,
    upto: Optional[pd.Timestamp] = None,
) -> pd.Series:
    """Filtered regime label for every date, using data up to that date only.

    ``upto`` truncates the observation series first. That is not cosmetic: it is how the
    no-look-ahead test proves the labels are filtered, by checking that truncating the
    future leaves the past labels bit-identical.
    """
    obs, dates = build_observations(index, cfg.regime.vol_window)
    if upto is not None:
        keep = dates <= upto
        obs, dates = obs[keep], dates[keep]
    z = fitted.standardise(obs)
    m = fitted.model
    variances = diag_variances(m)
    post = forward_filter(z, m.startprob_, m.transmat_, m.means_, variances)
    states = np.argmax(post, axis=1)
    return pd.Series([fitted.names[int(s)] for s in states], index=dates, name="regime")


def regime_labels_for_window(
    index: pd.Series, cfg: Config, window, panel_index: pd.DatetimeIndex
) -> Tuple[pd.Series, pd.DataFrame]:
    """Fit on the window's formation block, then filter through formation **and** trading.

    Returns ``(labels, state_stats)``. The labels cover both blocks because the
    calibration residuals from the formation block must be tagged with the regime at
    their own forecast origin (spec 5.5), not just the trading rows.
    """
    formation_dates = panel_index[window.form_start : window.form_end]
    fitted = fit_regime_model(index, cfg, formation_dates)
    labels = filtered_labels(index, fitted, cfg,
                             upto=panel_index[window.trade_end - 1])
    return labels, fitted.state_stats
