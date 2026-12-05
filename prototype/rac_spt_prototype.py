"""
CONFORMAL PREDICTION-BASED SELECTIVE PAIRS TRADING
=================================================

Research prototype using Yahoo Finance data (yfinance).

Pipeline
--------
1. Download adjusted daily prices.
2. Select candidate pairs using formation-period correlation and
   Engle-Granger cointegration.
3. Estimate a fixed OLS hedge ratio on the formation period.
4. Construct spread features and a five-day-ahead spread-change target.
5. Fit a Random Forest in a leakage-aware rolling walk-forward process.
6. Calibrate prediction intervals using rolling split-conformal residuals.
7. Optionally adapt the miscoverage level using an ACI-style update.
8. Accept only high-confidence mean-reversion signals.
9. Size positions inversely to normalized interval width.
10. Backtest with two-leg transaction costs and compare with a
    conventional z-score baseline.
11. Save pair selection, forecasts, trade logs, metrics and charts.

IMPORTANT RESEARCH NOTES
------------------------
- This is a research/educational prototype, not investment advice.
- Yahoo Finance data from yfinance is intended for personal/research use;
  check Yahoo's terms before any other use.
- The default universes are illustrative current ticker lists, not
  point-in-time historical constituents. This creates survivorship bias.
- A fixed formation-period hedge ratio is used to keep the prototype
  interpretable. Dynamic hedge ratios are a possible extension.
- Conformal marginal coverage guarantees rely on exchangeability.
  Financial time series are dependent/nonstationary; report empirical
  coverage and treat rolling/ACI calibration as an empirical adaptation,
  not a guarantee of conditional coverage.
- Backtest uses close-to-close daily returns and approximate proportional
  costs. It does not model bid/ask quotes, market impact, borrow fees,
  short-sale availability, taxes, dividends beyond adjusted prices,
  partial fills or intraday execution.
- For a publication, validate with point-in-time universes, delisted
  securities, realistic execution and an untouched final test period.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm

from statsmodels.tsa.stattools import coint
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =============================================================================
# 1. CONFIGURATION — EDIT THIS SECTION
# =============================================================================

@dataclass
class Config:
    # "US", "INDIA", or "BOTH"
    markets: str = "BOTH"

    start_date: str = "2018-01-01"
    # None means use today's date + 1 day (Yahoo end date is exclusive).
    end_date: Optional[str] = None

    # Pair formation is performed only before this date.
    formation_end: str = "2021-01-01"
    test_start: str = "2021-01-01"

    # Pair selection
    min_correlation: float = 0.65
    coint_pvalue: float = 0.05
    require_bh_filter: bool = False  # set True for stricter FDR-controlled selection
    max_pairs: int = 5
    min_formation_observations: int = 400

    # Prediction and conformal calibration
    horizon: int = 5
    train_window: int = 504
    calibration_window: int = 126
    min_train_observations: int = 252
    min_calibration_observations: int = 80
    model_refit_every: int = 21
    target_miscoverage: float = 0.10   # nominal 90% interval
    use_aci_alpha_update: bool = True
    aci_gamma: float = 0.01
    min_alpha: float = 0.02
    max_alpha: float = 0.40

    # Trading
    entry_z: float = 2.0
    exit_z: float = 0.50
    max_holding_days: int = 5
    cost_per_leg: float = 0.001       # 0.10% of each leg's notional
    extra_cost_buffer: float = 0.0002
    max_uncertainty_weight: float = 1.0

    # Model
    n_estimators: int = 250
    max_depth: int = 6
    min_samples_leaf: int = 5
    random_state: int = 42

    # Data / output
    output_dir: str = "conformal_pairs_results"
    random_seed: int = 42


CFG = Config()

US_UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "TSLA", "JPM", "BAC", "GS",
    "WMT", "COST", "HD", "LOW", "KO",
    "PEP", "XOM", "CVX", "CSCO", "ORCL"
]

INDIA_UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "INFY.NS", "ITC.NS", "LT.NS", "SBIN.NS", "AXISBANK.NS",
    "KOTAKBANK.NS", "BHARTIARTL.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "ULTRACEMCO.NS", "WIPRO.NS", "HCLTECH.NS",
    "BAJFINANCE.NS", "NTPC.NS", "ONGC.NS"
]

FEATURES = [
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
]


# =============================================================================
# 2. LOGGING AND UTILITIES
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
LOGGER = logging.getLogger("ConformalPairs")


def ensure_output_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_end_date(cfg: Config) -> str:
    if cfg.end_date:
        return cfg.end_date
    return (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def safe_market_name(ticker: str) -> str:
    return "INDIA" if ticker.endswith(".NS") else "US"


# =============================================================================
# 3. YAHOO FINANCE DATA DOWNLOAD
# =============================================================================

def download_prices(tickers: List[str], cfg: Config) -> pd.DataFrame:
    """
    Download adjusted daily closing prices.

    yfinance's download output can have MultiIndex columns depending on
    version/options. This function handles both common layouts.
    """
    end_date = get_end_date(cfg)
    LOGGER.info(
        "Downloading %d tickers from %s to %s",
        len(tickers), cfg.start_date, end_date
    )

    raw = yf.download(
        tickers=tickers,
        start=cfg.start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True,
        actions=False,
        group_by="column",
        progress=True,
        threads=True,
        repair=True,
        multi_level_index=False
    )

    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data.")

    if isinstance(raw.columns, pd.MultiIndex):
        # Typical structure: first level contains OHLCV fields.
        if "Close" in raw.columns.get_level_values(0):
            close = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(1):
            close = raw.xs("Close", axis=1, level=1).copy()
        else:
            raise RuntimeError("Could not locate Close in yfinance MultiIndex output.")
    else:
        if "Close" not in raw.columns:
            raise RuntimeError("Could not locate Close column in yfinance output.")
        close = raw[["Close"]].copy()
        if len(tickers) == 1:
            close.columns = tickers

    if isinstance(close, pd.Series):
        close = close.to_frame()

    # Ensure expected ticker names are used.
    available = [t for t in tickers if t in close.columns]
    close = close[available].copy()
    close.index = pd.to_datetime(close.index)
    close = close.sort_index()
    close = close[~close.index.duplicated(keep="last")]

    # Do not forward-fill long gaps. Pairwise alignment is performed later.
    close = close.replace([np.inf, -np.inf], np.nan)
    close = close.dropna(axis=1, how="all")

    LOGGER.info(
        "Downloaded prices: %d dates x %d available tickers",
        close.shape[0], close.shape[1]
    )
    return close


# =============================================================================
# 4. PAIR SELECTION ON FORMATION DATA ONLY
# =============================================================================

def benjamini_hochberg(p_values: List[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p

    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    result = np.empty(n, dtype=float)
    result[order] = adjusted
    return result


def select_pairs(
    prices: pd.DataFrame,
    cfg: Config,
    market_name: str
) -> pd.DataFrame:
    """
    Select pairs using only data before formation_end.
    Candidate pairs must pass correlation and Engle-Granger cointegration.
    A non-overlap filter selects at most max_pairs.
    """
    formation_end = pd.Timestamp(cfg.formation_end)
    formation_prices = prices.loc[prices.index < formation_end]
    formation_returns = np.log(formation_prices).diff()

    candidates = []

    tickers = list(formation_prices.columns)

    LOGGER.info(
        "[%s] Pair selection on formation period: %s to %s",
        market_name,
        formation_prices.index.min(),
        formation_prices.index.max()
    )

    for a, b in itertools.combinations(tickers, 2):
        pair = formation_prices[[a, b]].dropna()

        if len(pair) < cfg.min_formation_observations:
            continue

        pair_returns = np.log(pair).diff().dropna()
        if len(pair_returns) < cfg.min_formation_observations - 1:
            continue

        corr = pair_returns[a].corr(pair_returns[b])
        if not np.isfinite(corr) or corr < cfg.min_correlation:
            continue

        try:
            coint_stat, p_value, critical_values = coint(
                np.log(pair[a]).values,
                np.log(pair[b]).values,
                trend="c",
                autolag="aic"
            )
        except Exception as exc:
            LOGGER.warning("Cointegration failed for %s-%s: %s", a, b, exc)
            continue

        # OLS: log(A) = alpha + beta*log(B) + residual
        x = sm.add_constant(np.log(pair[b]))
        ols = sm.OLS(np.log(pair[a]), x).fit()
        alpha = float(ols.params.iloc[0])
        beta = float(ols.params.iloc[1])

        if not np.isfinite(beta):
            continue

        candidates.append({
            "market": market_name,
            "stock_a": a,
            "stock_b": b,
            "correlation": float(corr),
            "coint_stat": float(coint_stat),
            "coint_pvalue": float(p_value),
            "alpha": alpha,
            "beta": beta,
            "formation_n": int(len(pair)),
            "formation_start": pair.index.min(),
            "formation_end": pair.index.max()
        })

    if not candidates:
        LOGGER.warning("[%s] No candidate pairs passed initial filters.", market_name)
        return pd.DataFrame()

    result = pd.DataFrame(candidates)
    result["coint_qvalue"] = benjamini_hochberg(
        result["coint_pvalue"].tolist()
    )

    # Raw p-value is the default exploratory filter so a small demonstration
    # universe does not automatically return zero pairs. BH q-values are saved.
    # For stricter FDR-controlled selection, set require_bh_filter=True.
    if cfg.require_bh_filter:
        result = result[result["coint_qvalue"] < cfg.coint_pvalue].copy()
    else:
        result = result[result["coint_pvalue"] < cfg.coint_pvalue].copy()

    if result.empty:
        LOGGER.warning("[%s] No pairs passed BH-adjusted cointegration filter.", market_name)
        return result

    # Ranking is deliberately transparent; not an optimized trading score.
    result["selection_score"] = (
        -np.log10(np.maximum(result["coint_qvalue"], 1e-12))
        + result["correlation"]
    )
    result = result.sort_values(
        ["selection_score", "correlation"],
        ascending=False
    )

    # Select non-overlapping pairs (a stock can appear in only one selected pair).
    selected = []
    used_stocks = set()

    for _, row in result.iterrows():
        a, b = row["stock_a"], row["stock_b"]
        if a in used_stocks or b in used_stocks:
            continue
        selected.append(row)
        used_stocks.update([a, b])
        if len(selected) >= cfg.max_pairs:
            break

    selected_df = pd.DataFrame(selected).reset_index(drop=True)
    LOGGER.info("[%s] Selected %d non-overlapping pairs.", market_name, len(selected_df))
    return selected_df


# =============================================================================
# 5. SPREAD AND FEATURE CONSTRUCTION
# =============================================================================

def build_pair_frame(
    prices: pd.DataFrame,
    pair_row: pd.Series,
    cfg: Config
) -> pd.DataFrame:
    a = pair_row["stock_a"]
    b = pair_row["stock_b"]
    alpha = float(pair_row["alpha"])
    beta = float(pair_row["beta"])

    pair_prices = prices[[a, b]].dropna().copy()
    log_a = np.log(pair_prices[a])
    log_b = np.log(pair_prices[b])

    frame = pd.DataFrame(index=pair_prices.index)
    frame["price_a"] = pair_prices[a]
    frame["price_b"] = pair_prices[b]
    frame["log_a"] = log_a
    frame["log_b"] = log_b
    frame["return_a"] = log_a.diff()
    frame["return_b"] = log_b.diff()

    # Fixed hedge ratio estimated only on formation period.
    frame["spread"] = log_a - alpha - beta * log_b

    window = 20
    frame["spread_mean"] = frame["spread"].rolling(window).mean()
    frame["spread_std"] = frame["spread"].rolling(window).std(ddof=1)
    frame["zscore"] = (
        (frame["spread"] - frame["spread_mean"])
        / frame["spread_std"].replace(0, np.nan)
    )

    frame["spread_change"] = frame["spread"].diff()
    frame["spread_volatility"] = frame["spread_change"].rolling(20).std()
    frame["zscore_change"] = frame["zscore"].diff()
    frame["momentum_5"] = frame["spread"] - frame["spread"].shift(5)
    frame["momentum_10"] = frame["spread"] - frame["spread"].shift(10)

    rolling_vol_mean = frame["spread_volatility"].rolling(60).mean()
    frame["volatility_ratio"] = (
        frame["spread_volatility"]
        / rolling_vol_mean.replace(0, np.nan)
    )

    frame["correlation_20"] = (
        frame["return_a"].rolling(20).corr(frame["return_b"])
    )

    # Forecast target: future spread change over H trading sessions.
    h = cfg.horizon
    frame["target"] = frame["spread"].shift(-h) - frame["spread"]

    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=FEATURES).copy()

    # Keep final rows even if their target has not matured; this is useful
    # for live predictions. The backtest will evaluate only matured targets.
    return frame


# =============================================================================
# 6. CONFORMAL QUANTILE
# =============================================================================

def finite_sample_conformal_quantile(
    residuals: np.ndarray,
    alpha: float
) -> float:
    """
    Split-conformal finite-sample order statistic.
    Returns infinity if the requested rank exceeds calibration sample size.
    """
    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]

    n = len(residuals)
    if n == 0:
        return np.inf

    alpha = float(np.clip(alpha, 1e-6, 0.999999))
    k = int(math.ceil((n + 1) * (1.0 - alpha)))

    if k > n:
        return np.inf

    return float(np.partition(residuals, k - 1)[k - 1])


# =============================================================================
# 7. WALK-FORWARD RF + ROLLING CONFORMAL + OPTIONAL ACI ALPHA
# =============================================================================

def make_rf(cfg: Config) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,
        max_features=0.8,
        random_state=cfg.random_state,
        n_jobs=-1
    )


def walk_forward_conformal(
    frame: pd.DataFrame,
    pair_row: pd.Series,
    cfg: Config
) -> pd.DataFrame:
    """
    At each forecast origin i:
      - Only labels whose H-day outcome has matured are eligible.
      - Calibration uses the latest matured calibration_window observations.
      - Training ends before the calibration origins' target windows.
      - Model refits every model_refit_every observations.
      - Calibration residuals are recalculated using the current rolling
        calibration window.
      - ACI-style alpha update uses only a previously matured forecast.
    """
    frame = frame.copy().sort_index()
    test_start = pd.Timestamp(cfg.test_start)
    test_positions = np.where(frame.index >= test_start)[0]

    if len(test_positions) == 0:
        LOGGER.warning("No test observations after %s.", cfg.test_start)
        return pd.DataFrame()

    h = cfg.horizon
    model = None
    last_fit_position = None
    alpha_current = cfg.target_miscoverage

    # Store forecast intervals by positional origin for later ACI updates.
    interval_history: Dict[int, Tuple[float, float]] = {}

    records = []

    X_all = frame[FEATURES]
    y_all = frame["target"]

    for i in test_positions:
        # Last forecast origin whose H-day target is known as of date i.
        matured_end = i - h
        if matured_end < 0:
            continue

        cal_end = matured_end
        cal_start = cal_end - cfg.calibration_window + 1

        # Gap of H origins between training and calibration to prevent
        # overlapping target windows across the train/calibration boundary.
        train_end = cal_start - h - 1
        train_start = train_end - cfg.train_window + 1

        if cal_start < 0 or train_start < 0:
            continue

        train_positions = np.arange(train_start, train_end + 1)
        cal_positions = np.arange(cal_start, cal_end + 1)

        if len(train_positions) < cfg.min_train_observations:
            continue
        if len(cal_positions) < cfg.min_calibration_observations:
            continue

        # Update ACI-style alpha when the forecast from i-H matures.
        matured_origin = i - h
        if cfg.use_aci_alpha_update and matured_origin in interval_history:
            lo_old, hi_old = interval_history[matured_origin]
            actual_old = float(y_all.iloc[matured_origin])
            miss = int(actual_old < lo_old or actual_old > hi_old)

            alpha_current += cfg.aci_gamma * (
                cfg.target_miscoverage - miss
            )
            alpha_current = float(np.clip(
                alpha_current, cfg.min_alpha, cfg.max_alpha
            ))

        # Refit model at a fixed interval. On refit, train only on samples
        # whose targets are fully known before the calibration block begins.
        should_refit = (
            model is None
            or last_fit_position is None
            or (i - last_fit_position) >= cfg.model_refit_every
        )

        if should_refit:
            model = make_rf(cfg)
            model.fit(
                X_all.iloc[train_positions],
                y_all.iloc[train_positions]
            )
            last_fit_position = i

        # Recompute rolling calibration residuals using the current model.
        X_cal = X_all.iloc[cal_positions]
        y_cal = y_all.iloc[cal_positions].values
        cal_predictions = model.predict(X_cal)
        residuals = np.abs(y_cal - cal_predictions)

        q = finite_sample_conformal_quantile(
            residuals, alpha_current
        )

        # Forecast at current date i.
        x_now = X_all.iloc[[i]]
        prediction = float(model.predict(x_now)[0])

        lower = prediction - q
        upper = prediction + q

        interval_history[i] = (lower, upper)

        z = float(frame["zscore"].iloc[i])
        spread_vol = float(frame["spread_volatility"].iloc[i])
        beta = float(pair_row["beta"])

        # Approximate round-trip cost in normalized spread units.
        # Normalized hedge weights have total gross exposure of 1.
        round_trip_cost = (
            2.0 * cfg.cost_per_leg
            + cfg.extra_cost_buffer
        )
        cost_buffer = round_trip_cost * (1.0 + abs(beta))

        # Selective direction rule.
        signal = 0
        if z <= -cfg.entry_z and lower > cost_buffer:
            signal = 1       # Long spread: expect spread to increase.
        elif z >= cfg.entry_z and upper < -cost_buffer:
            signal = -1      # Short spread: expect spread to decrease.

        # Uncertainty-based sizing. Width is scaled by recent spread
        # volatility and the square root of forecast horizon.
        width = upper - lower
        scale = max(
            2.0 * spread_vol * math.sqrt(h),
            1e-8
        )
        normalized_uncertainty = width / scale

        uncertainty_weight = 1.0 / (1.0 + normalized_uncertainty)
        uncertainty_weight = float(np.clip(
            uncertainty_weight, 0.0, cfg.max_uncertainty_weight
        ))

        if signal == 0:
            uncertainty_weight = 0.0

        actual_target = (
            float(y_all.iloc[i])
            if np.isfinite(y_all.iloc[i])
            else np.nan
        )

        records.append({
            "date": frame.index[i],
            "position": i,
            "zscore": z,
            "prediction": prediction,
            "lower": lower,
            "upper": upper,
            "interval_width": width,
            "alpha_current": alpha_current,
            "q_conformal": q,
            "signal": signal,
            "position_weight": uncertainty_weight,
            "cost_buffer": cost_buffer,
            "actual_target": actual_target,
            "spread_volatility": spread_vol
        })

    if not records:
        LOGGER.warning(
            "No walk-forward predictions generated. Try a longer history "
            "or reduce train/calibration window requirements."
        )
        return pd.DataFrame()

    result = pd.DataFrame(records).set_index("date").sort_index()
    return result


# =============================================================================
# 8. BASELINE SIGNALS
# =============================================================================

def make_baseline_results(
    frame: pd.DataFrame,
    cfg: Config
) -> pd.DataFrame:
    test = frame.loc[frame.index >= pd.Timestamp(cfg.test_start)].copy()

    if test.empty:
        return pd.DataFrame()

    result = pd.DataFrame(index=test.index)
    result["zscore"] = test["zscore"]
    result["signal"] = 0
    result["position_weight"] = 0.0

    result.loc[
        result["zscore"] <= -cfg.entry_z, "signal"
    ] = 1
    result.loc[
        result["zscore"] >= cfg.entry_z, "signal"
    ] = -1

    result.loc[result["signal"] != 0, "position_weight"] = 1.0
    return result


# =============================================================================
# 9. TWO-LEG EVENT-DRIVEN BACKTEST
# =============================================================================

def backtest_one_pair(
    frame: pd.DataFrame,
    signals: pd.DataFrame,
    pair_row: pd.Series,
    cfg: Config,
    strategy_name: str
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Signal is generated at close t and executed at the next session.
    Positions are held for at most horizon days or exited if the spread
    returns inside exit_z. Costs are charged on both entry and exit.

    Returns are approximated from daily log returns of the two legs.
    """
    beta = float(pair_row["beta"])

    # Dollar-neutral-ish normalized hedge weights.
    gross = 1.0 + abs(beta)
    weight_a = 1.0 / gross
    weight_b = -beta / gross

    test_start = pd.Timestamp(cfg.test_start)
    dates = frame.index[frame.index >= test_start]

    if len(dates) < 2 or signals.empty:
        return pd.Series(dtype=float), pd.DataFrame()

    daily_returns = pd.Series(0.0, index=dates, dtype=float)
    trades = []

    position = 0
    current_weight = 0.0
    holding_days = 0
    entry_date = None
    entry_signal_z = np.nan
    trade_return_accum = 0.0

    # First test date cannot earn a return from a signal made before
    # the test period, so begin execution on the second test session.
    for j in range(1, len(dates)):
        date = dates[j]
        signal_date = dates[j - 1]

        # Enter at previous session's close; earn return over current day.
        entry_cost = 0.0
        if position == 0 and signal_date in signals.index:
            sig = int(signals.loc[signal_date, "signal"])
            proposed_weight = float(
                signals.loc[signal_date, "position_weight"]
            )

            if sig != 0 and proposed_weight > 0:
                position = sig
                current_weight = proposed_weight
                holding_days = 0
                entry_date = date
                entry_signal_z = float(
                    signals.loc[signal_date, "zscore"]
                )
                trade_return_accum = 0.0

                entry_cost = (
                    cfg.cost_per_leg
                    * (abs(weight_a) + abs(weight_b))
                    * current_weight
                )

        ra = frame.loc[date, "return_a"]
        rb = frame.loc[date, "return_b"]

        if not np.isfinite(ra) or not np.isfinite(rb):
            ra = 0.0
            rb = 0.0

        gross_day_return = 0.0
        exit_cost = 0.0
        should_exit = False

        if position != 0:
            gross_day_return = (
                position
                * current_weight
                * (weight_a * float(ra) + weight_b * float(rb))
            )
            holding_days += 1

            current_z = (
                float(frame.loc[date, "zscore"])
                if np.isfinite(frame.loc[date, "zscore"])
                else np.nan
            )

            if (
                holding_days >= cfg.max_holding_days
                or (
                    np.isfinite(current_z)
                    and abs(current_z) <= cfg.exit_z
                )
            ):
                should_exit = True
                exit_cost = (
                    cfg.cost_per_leg
                    * (abs(weight_a) + abs(weight_b))
                    * current_weight
                )

        net_day_return = gross_day_return - entry_cost - exit_cost
        daily_returns.loc[date] = net_day_return

        if position != 0:
            trade_return_accum += net_day_return

        if should_exit:
            trades.append({
                "strategy": strategy_name,
                "entry_date": entry_date,
                "exit_date": date,
                "side": "LONG_SPREAD" if position == 1 else "SHORT_SPREAD",
                "entry_zscore": entry_signal_z,
                "holding_days": holding_days,
                "position_weight": current_weight,
                "net_trade_return_approx": trade_return_accum
            })

            position = 0
            current_weight = 0.0
            holding_days = 0
            entry_date = None
            entry_signal_z = np.nan
            trade_return_accum = 0.0

    # If a position remains open at the end, close it and charge exit cost.
    if position != 0:
        last_date = dates[-1]
        exit_cost = (
            cfg.cost_per_leg
            * (abs(weight_a) + abs(weight_b))
            * current_weight
        )
        daily_returns.loc[last_date] -= exit_cost
        trade_return_accum -= exit_cost

        trades.append({
            "strategy": strategy_name,
            "entry_date": entry_date,
            "exit_date": last_date,
            "side": "LONG_SPREAD" if position == 1 else "SHORT_SPREAD",
            "entry_zscore": entry_signal_z,
            "holding_days": holding_days,
            "position_weight": current_weight,
            "net_trade_return_approx": trade_return_accum
        })

    trade_log = pd.DataFrame(trades)
    return daily_returns, trade_log


# =============================================================================
# 10. PERFORMANCE AND CONFORMAL METRICS
# =============================================================================

def performance_metrics(
    daily_returns: pd.Series,
    trade_log: pd.DataFrame
) -> Dict[str, float]:
    r = pd.Series(daily_returns).fillna(0.0).astype(float)

    if len(r) == 0:
        return {}

    equity = (1.0 + r).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0

    total_return = float(equity.iloc[-1] - 1.0)
    years = max(len(r) / 252.0, 1.0 / 252.0)
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0)

    ann_vol = float(r.std(ddof=1) * np.sqrt(252)) if len(r) > 1 else 0.0
    sharpe = (
        float(r.mean() / r.std(ddof=1) * np.sqrt(252))
        if len(r) > 1 and r.std(ddof=1) > 0 else np.nan
    )

    downside = r[r < 0]
    downside_std = downside.std(ddof=1) if len(downside) > 1 else np.nan
    sortino = (
        float(r.mean() / downside_std * np.sqrt(252))
        if pd.notna(downside_std) and downside_std > 0 else np.nan
    )

    if not trade_log.empty and "net_trade_return_approx" in trade_log:
        tr = trade_log["net_trade_return_approx"].astype(float)
        wins = tr[tr > 0]
        losses = tr[tr < 0]
        win_rate = float((tr > 0).mean())
        profit_factor = (
            float(wins.sum() / abs(losses.sum()))
            if len(losses) and abs(losses.sum()) > 0
            else np.inf if len(wins) else np.nan
        )
        trade_count = int(len(tr))
        avg_trade = float(tr.mean())
    else:
        win_rate = np.nan
        profit_factor = np.nan
        trade_count = 0
        avg_trade = np.nan

    return {
        "Total_Return": total_return,
        "CAGR": cagr,
        "Annualized_Volatility": ann_vol,
        "Sharpe_Ratio": sharpe,
        "Sortino_Ratio": sortino,
        "Maximum_Drawdown": float(drawdown.min()),
        "Trade_Count": trade_count,
        "Win_Rate": win_rate,
        "Profit_Factor": profit_factor,
        "Average_Trade_Return": avg_trade
    }


def conformal_diagnostics(
    forecasts: pd.DataFrame,
    nominal_coverage: float
) -> Dict[str, float]:
    if forecasts.empty:
        return {}

    valid = forecasts.dropna(
        subset=["actual_target", "lower", "upper"]
    )

    if valid.empty:
        return {}

    actual = valid["actual_target"].values
    lower = valid["lower"].values
    upper = valid["upper"].values

    covered = (actual >= lower) & (actual <= upper)

    # Standard interval score / Winkler-style score.
    alpha = 1.0 - nominal_coverage
    width = upper - lower
    score = width.copy()
    score += (2.0 / alpha) * (lower - actual) * (actual < lower)
    score += (2.0 / alpha) * (actual - upper) * (actual > upper)

    return {
        "Nominal_Coverage": nominal_coverage,
        "Empirical_Coverage": float(np.mean(covered)),
        "Mean_Interval_Width": float(np.mean(width)),
        "Coverage_Error": float(np.mean(covered) - nominal_coverage),
        "Mean_Interval_Score": float(np.mean(score)),
        "Rejection_Rate": float((forecasts["signal"] == 0).mean()),
        "Forecast_Count": int(len(valid))
    }


# =============================================================================
# 11. RUN ONE MARKET
# =============================================================================

def run_market(
    market_name: str,
    tickers: List[str],
    cfg: Config,
    out_root: Path
) -> None:
    LOGGER.info("=" * 80)
    LOGGER.info("RUNNING MARKET: %s", market_name)
    LOGGER.info("=" * 80)

    market_dir = ensure_output_dir(str(out_root / market_name.lower()))

    prices = download_prices(tickers, cfg)
    prices.to_csv(market_dir / "adjusted_close_prices.csv")

    selected = select_pairs(prices, cfg, market_name)
    if selected.empty:
        LOGGER.warning("[%s] No selected pairs; market skipped.", market_name)
        return

    selected.to_csv(market_dir / "selected_pairs.csv", index=False)

    all_pair_daily = {}
    all_baseline_daily = {}
    all_trades_cp = []
    all_trades_baseline = []
    all_forecasts = []
    pair_summary = []

    for pair_number, pair_row in selected.iterrows():
        a = pair_row["stock_a"]
        b = pair_row["stock_b"]
        pair_name = f"{a}__{b}"

        LOGGER.info("[%s] Processing pair %s (%d/%d)",
                    market_name, pair_name, pair_number + 1, len(selected))

        frame = build_pair_frame(prices, pair_row, cfg)

        if frame.empty:
            LOGGER.warning("No usable feature data for %s.", pair_name)
            continue

        forecasts = walk_forward_conformal(frame, pair_row, cfg)
        if forecasts.empty:
            LOGGER.warning("No forecasts generated for %s.", pair_name)
            continue

        baseline_signals = make_baseline_results(frame, cfg)

        cp_returns, cp_trades = backtest_one_pair(
            frame, forecasts, pair_row, cfg, "Conformal_Selective"
        )
        base_returns, base_trades = backtest_one_pair(
            frame, baseline_signals, pair_row, cfg, "ZScore_Baseline"
        )

        if cp_returns.empty or base_returns.empty:
            continue

        all_pair_daily[pair_name] = cp_returns
        all_baseline_daily[pair_name] = base_returns

        if not cp_trades.empty:
            cp_trades["pair"] = pair_name
            all_trades_cp.append(cp_trades)

        if not base_trades.empty:
            base_trades["pair"] = pair_name
            all_trades_baseline.append(base_trades)

        f = forecasts.copy()
        f["pair"] = pair_name
        all_forecasts.append(f)

        # Pair-level diagnostics
        diag = conformal_diagnostics(
            forecasts, 1.0 - cfg.target_miscoverage
        )
        pair_summary.append({
            "pair": pair_name,
            "stock_a": a,
            "stock_b": b,
            "correlation": pair_row["correlation"],
            "coint_pvalue": pair_row["coint_pvalue"],
            "coint_qvalue": pair_row["coint_qvalue"],
            "beta": pair_row["beta"],
            **diag
        })

        forecasts.to_csv(
            market_dir / f"forecasts_{pair_name}.csv"
        )

    if not all_pair_daily:
        LOGGER.warning("[%s] No pair backtests completed.", market_name)
        return

    # Equal capital allocation across successfully backtested, non-overlap pairs.
    cp_matrix = pd.concat(all_pair_daily, axis=1).fillna(0.0)
    baseline_matrix = pd.concat(all_baseline_daily, axis=1).fillna(0.0)

    portfolio_cp = cp_matrix.mean(axis=1)
    portfolio_baseline = baseline_matrix.mean(axis=1)

    cp_trades = (
        pd.concat(all_trades_cp, ignore_index=True)
        if all_trades_cp else pd.DataFrame()
    )
    baseline_trades = (
        pd.concat(all_trades_baseline, ignore_index=True)
        if all_trades_baseline else pd.DataFrame()
    )

    cp_metrics = performance_metrics(portfolio_cp, cp_trades)
    baseline_metrics = performance_metrics(
        portfolio_baseline, baseline_trades
    )

    metrics_table = pd.DataFrame([
        {"Market": market_name, "Strategy": "ZScore_Baseline", **baseline_metrics},
        {"Market": market_name, "Strategy": "Conformal_Selective", **cp_metrics}
    ])

    if all_forecasts:
        forecast_all = pd.concat(all_forecasts)
        cp_diag = conformal_diagnostics(
            forecast_all, 1.0 - cfg.target_miscoverage
        )
        for key, value in cp_diag.items():
            metrics_table.loc[
                metrics_table["Strategy"] == "Conformal_Selective", key
            ] = value

        forecast_all.to_csv(market_dir / "all_forecasts.csv")

    metrics_table.to_csv(market_dir / "performance_comparison.csv", index=False)

    pd.DataFrame(pair_summary).to_csv(
        market_dir / "pair_diagnostics.csv", index=False
    )

    cp_trades.to_csv(market_dir / "conformal_trade_log.csv", index=False)
    baseline_trades.to_csv(
        market_dir / "baseline_trade_log.csv", index=False
    )

    portfolio = pd.DataFrame({
        "Conformal_Selective": portfolio_cp,
        "ZScore_Baseline": portfolio_baseline
    })
    portfolio["Equity_Conformal"] = (1 + portfolio["Conformal_Selective"]).cumprod()
    portfolio["Equity_Baseline"] = (1 + portfolio["ZScore_Baseline"]).cumprod()
    portfolio.to_csv(market_dir / "portfolio_returns_and_equity.csv")

    # Equity chart
    plt.figure(figsize=(12, 6))
    plt.plot(
        portfolio.index,
        portfolio["Equity_Conformal"],
        label="Conformal selective"
    )
    plt.plot(
        portfolio.index,
        portfolio["Equity_Baseline"],
        label="Z-score baseline"
    )
    plt.title(f"{market_name}: Equity Curve Comparison")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(market_dir / "equity_curve.png", dpi=160)
    plt.close()

    # Drawdown chart
    plt.figure(figsize=(12, 5))
    for col, label in [
        ("Equity_Conformal", "Conformal selective"),
        ("Equity_Baseline", "Z-score baseline")
    ]:
        eq = portfolio[col]
        dd = eq / eq.cummax() - 1
        plt.plot(dd.index, dd, label=label)

    plt.title(f"{market_name}: Drawdown Comparison")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(market_dir / "drawdown.png", dpi=160)
    plt.close()

    LOGGER.info("[%s] Results saved in %s", market_name, market_dir.resolve())
    LOGGER.info("\n%s", metrics_table.to_string(index=False))


# =============================================================================
# 12. MAIN
# =============================================================================

def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    np.random.seed(CFG.random_seed)

    out_root = ensure_output_dir(CFG.output_dir)

    markets_to_run = []
    if CFG.markets.upper() in ("US", "BOTH"):
        markets_to_run.append(("US", US_UNIVERSE))
    if CFG.markets.upper() in ("INDIA", "BOTH"):
        markets_to_run.append(("INDIA", INDIA_UNIVERSE))

    if not markets_to_run:
        raise ValueError("CFG.markets must be US, INDIA, or BOTH.")

    LOGGER.info("Starting conformal selective pairs-trading experiment.")
    LOGGER.info("Configuration: %s", CFG)

    for market_name, tickers in markets_to_run:
        try:
            run_market(market_name, tickers, CFG, out_root)
        except Exception as exc:
            LOGGER.exception("Market %s failed: %s", market_name, exc)

    LOGGER.info("Experiment completed. Output directory: %s", out_root.resolve())


if __name__ == "__main__":
    main()
