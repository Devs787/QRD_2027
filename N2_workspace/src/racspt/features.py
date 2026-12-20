"""Spread, z-score, features and target for one pair (spec 5.3, milestone M3).

Ported from ``build_pair_frame`` in the prototype, with the market features the porting
map (spec 4.1) requires added, and the regime one-hot left as an optional column that
only strategy A5 switches on.

Everything here is a **causal** transform: every value at row ``t`` is a function of rows
``<= t`` only. The single exception is ``target``, which is deliberately a *future*
quantity (``s_{t+h} - s_t``) and is the thing being predicted — it is never a feature, and
``conformal.py``'s maturity rule is what stops it being used before it is knowable.

Why one wide ``DataFrame`` per pair rather than a dict of arrays: rolling windows,
``shift`` and index-aligned differences are exactly what pandas is for, and keeping the
shared ``DatetimeIndex`` means a feature row and its target row can never be mismatched
by an off-by-one. The frame is converted to a NumPy array only at the boundary with
scikit-learn, which wants a contiguous ``float64`` matrix anyway.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Config

# The prototype's 11 features, plus the 2 market features the spec adds. A module-level
# tuple (immutable, ordered) because column *order* is part of the contract with the
# model: a RandomForest trained on this order must be predicted on the same order, and a
# list could be mutated by a caller between fit and predict.
FEATURE_COLUMNS: Tuple[str, ...] = (
    "zscore",
    "spread",
    "spread_change",
    "spread_volatility",
    "zscore_change",
    "momentum_5",
    "momentum_10",
    "volatility_ratio",
    "correlation_20",
    "return_a",
    "return_b",
    "mkt_return_5",        # market feature: index 5-day log return
    "mkt_vol_20",          # market feature: index 20-day realised volatility
)

# Window lengths baked into the prototype's feature definitions. They are named here
# rather than left as bare literals in the code (spec rule 4, "no hidden magic numbers").
# They are NOT config keys because the feature *names* encode them -- `momentum_5` and
# `correlation_20` would become lies if these were tunable -- and spec Section 9 does not
# list them. A sensitivity run that wanted other values would need new feature names.
MOMENTUM_SHORT: int = 5       # momentum_5
MOMENTUM_LONG: int = 10       # momentum_10
VOL_RATIO_MEAN_WINDOW: int = 60   # volatility_ratio denominator
MKT_RETURN_WINDOW: int = 5        # mkt_return_5

# Longest look-back any feature needs. volatility_ratio is a 60-day mean of a 20-day
# rolling std of a 1-day difference, so 60 + 20 + 1 = 81 rows. Derived, not hardcoded,
# so it stays correct if z_window changes. The spec says "up to 70 days"; the true
# figure is 81, and features are computed from prices *before* the formation window so
# that no formation row is lost to warm-up.
def _max_lookback(z_window: int = 20) -> int:
    return VOL_RATIO_MEAN_WINDOW + z_window + 1


MAX_LOOKBACK: int = _max_lookback()


def build_pair_frame(
    prices: pd.DataFrame,
    stock_a: str,
    stock_b: str,
    alpha: float,
    beta: float,
    cfg: Config,
    index_series: Optional[pd.Series] = None,
    regime_labels: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Build the per-pair feature frame.

    ``alpha`` and ``beta`` are **frozen** values handed in from pair selection on this
    window's formation block (spec 5.3). They are never re-estimated here: re-fitting the
    hedge ratio on data that includes the trading window is a classic look-ahead leak.

    ``prices`` should include ``MAX_LOOKBACK`` rows of history *before* the window so the
    rolling features are warm on the window's first row. That extra history is strictly
    past data, so using it leaks nothing.

    Rows whose features are incomplete are dropped. Rows whose *target* has not matured
    are **kept** (with ``target = NaN``), because the strategy must still produce a
    forecast on the last day of a window; the maturity rule in ``conformal.py`` is what
    prevents an immature target being used for calibration.
    """
    W = cfg.features.z_window
    h = cfg.features.horizon

    pair = prices[[stock_a, stock_b]].dropna()
    log_a = np.log(pair[stock_a])
    log_b = np.log(pair[stock_b])

    f = pd.DataFrame(index=pair.index)
    f["price_a"] = pair[stock_a]
    f["price_b"] = pair[stock_b]
    f["return_a"] = log_a.diff()
    f["return_b"] = log_b.diff()

    # Spread with the frozen hedge ratio.
    f["spread"] = log_a - alpha - beta * log_b

    # Rolling z-score. min_periods=W (pandas' default for .rolling(W) is W, but it is
    # stated explicitly here) so no value is produced from a partial window.
    roll = f["spread"].rolling(W, min_periods=W)
    f["spread_mean"] = roll.mean()
    f["spread_std"] = roll.std(ddof=1)
    # A zero std would give an infinite z. Replacing it with NaN makes the row drop out
    # rather than produce a ±inf that silently poisons the model.
    f["zscore"] = (f["spread"] - f["spread_mean"]) / f["spread_std"].replace(0.0, np.nan)

    f["spread_change"] = f["spread"].diff()
    f["spread_volatility"] = f["spread_change"].rolling(W, min_periods=W).std(ddof=1)
    f["zscore_change"] = f["zscore"].diff()
    f["momentum_5"] = f["spread"] - f["spread"].shift(MOMENTUM_SHORT)
    f["momentum_10"] = f["spread"] - f["spread"].shift(MOMENTUM_LONG)

    vol_mean_60 = f["spread_volatility"].rolling(
        VOL_RATIO_MEAN_WINDOW, min_periods=VOL_RATIO_MEAN_WINDOW
    ).mean()
    f["volatility_ratio"] = f["spread_volatility"] / vol_mean_60.replace(0.0, np.nan)

    f["correlation_20"] = f["return_a"].rolling(W, min_periods=W).corr(f["return_b"])

    # ---- market features (spec 5.3) ------------------------------------------------
    if index_series is not None:
        idx = index_series.reindex(f.index).ffill()
        log_idx = np.log(idx)
        f["mkt_return_5"] = log_idx - log_idx.shift(MKT_RETURN_WINDOW)
        f["mkt_vol_20"] = log_idx.diff().rolling(W, min_periods=W).std(ddof=1)
    else:
        # Zeros, not NaN: a synthetic or index-free run must still produce the same 13
        # columns so one trained model shape works everywhere. Constant columns are
        # harmless to a tree and are dropped by Ridge's standardiser.
        f["mkt_return_5"] = 0.0
        f["mkt_vol_20"] = 0.0

    # ---- A5 only: one-hot of the FILTERED regime label (spec 5.3, 5.6) -------------
    if regime_labels is not None:
        lab = regime_labels.reindex(f.index).ffill()
        for name in ("bear", "sideways", "bull"):
            f[f"regime_{name}"] = (lab == name).astype("float64")
        f["regime_label"] = lab

    # ---- target: the thing being forecast (spec 5.3) -------------------------------
    # shift(-h) looks h rows into the FUTURE on purpose. This column is the label, and
    # it is NaN for the last h rows, which is exactly the maturity boundary.
    f["target"] = f["spread"].shift(-h) - f["spread"]

    f = f.replace([np.inf, -np.inf], np.nan)
    # Drop rows with incomplete FEATURES only; immature targets are kept as NaN.
    f = f.dropna(subset=list(FEATURE_COLUMNS))
    return f


def feature_matrix(frame: pd.DataFrame, use_regime: bool = False) -> Tuple[np.ndarray, List[str]]:
    """Return ``(X, column_names)`` as a contiguous float64 array for scikit-learn.

    ``np.ascontiguousarray`` is explicit because sklearn copies non-contiguous input
    anyway; doing it once here makes the cost visible instead of hidden per call.
    """
    cols = list(FEATURE_COLUMNS)
    if use_regime:
        cols += [c for c in ("regime_bear", "regime_sideways", "regime_bull") if c in frame]
    X = np.ascontiguousarray(frame[cols].to_numpy(dtype="float64"))
    return X, cols


def mature_mask(frame: pd.DataFrame, horizon: int) -> np.ndarray:
    """Boolean mask of rows whose target is known (i.e. not NaN).

    A boolean NumPy array rather than an index: it is what both pandas (``frame[mask]``)
    and NumPy (``y[mask]``) accept, so the same object filters the frame and the arrays.
    """
    return frame["target"].notna().to_numpy()
