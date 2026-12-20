"""Performance, calibration, selection and significance metrics (spec Section 8).

Ported from ``performance_metrics`` / ``conformal_diagnostics`` in the prototype, with
the four corrections the porting map (spec 4.1) requires: the **signal rejection rate** is
measured over z-signal events rather than over all days, plus **block bootstrap**,
**volatility matching** and **coverage by regime**.

Three ideas here are load-bearing for the paper
-----------------------------------------------
1. **Volatility matching.** A4 and A5 trade smaller positions, so their lower drawdown is
   partly mechanical. Rescaling every strategy's returns to a common 10% annualised
   volatility makes drawdowns comparable. Sharpe is invariant to the rescale by
   construction, which is exactly why the comparison is fair: nothing about the
   risk-adjusted ranking changes, only the units in which drawdown is read.
2. **Block bootstrap.** Daily strategy returns are autocorrelated (positions are held for
   days), so an i.i.d. bootstrap would understate the standard error and manufacture
   significance. Resampling contiguous blocks of ~21 days preserves that dependence.
3. **The interval score.** PICP alone is gameable -- predict (-inf, inf) and cover
   everything. The Winkler score charges for width as well as misses, so it cannot be.

Data structures: metrics come back as ``dict[str, float]`` because they are written
straight to a one-row-per-strategy CSV and the key set differs by metric family. The
bootstrap works on a NumPy array because it draws 10,000 x n index arrays, which is a
vectorised integer-indexing job.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TRADING_DAYS = 252.0

# A daily return standard deviation below this is numerically zero for any real strategy
# (1e-12 is a ten-billionth of a basis point). The guard matters because floating-point
# arithmetic gives a CONSTANT series a std of ~1e-19 rather than exactly 0, so a plain
# `sd <= 0` check lets it through and Sharpe comes back as 7e16 instead of nan -- a
# number that would sail straight into a results table.
VOL_FLOOR = 1e-12


# ----------------------------------------------------------------------------------
# Return metrics
# ----------------------------------------------------------------------------------


def sharpe(returns: np.ndarray | pd.Series, periods: float = TRADING_DAYS) -> float:
    """Annualised Sharpe with a **zero risk-free rate** (stated, per spec Section 8).

    ``ddof=1`` (sample std) because these are a sample of realised returns, not a
    population. The sqrt-time scaling assumes i.i.d. returns, which they are not; the
    block bootstrap is what carries the uncertainty, and the paper says so.
    """
    r = np.asarray(returns, dtype="float64")
    r = r[np.isfinite(r)]
    if r.size < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or sd <= VOL_FLOOR:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(periods))


def sortino(returns: np.ndarray | pd.Series, periods: float = TRADING_DAYS) -> float:
    """Like Sharpe but penalising only downside deviation.

    The denominator divides by the **full** sample size, not the number of negative days:
    dividing by the count of losses would make a strategy with few, huge losses look
    better than one with many small ones.
    """
    r = np.asarray(returns, dtype="float64")
    r = r[np.isfinite(r)]
    if r.size < 2:
        return float("nan")
    downside = np.minimum(r, 0.0)
    dd = np.sqrt(np.sum(downside**2) / r.size)
    if not np.isfinite(dd) or dd <= VOL_FLOOR:
        return float("nan")
    return float(r.mean() / dd * np.sqrt(periods))


def max_drawdown(returns: np.ndarray | pd.Series) -> float:
    """Worst peak-to-trough fall of the cumulative **log** return curve, as a positive number.

    Returns are log returns, so the equity curve is ``exp(cumsum(r))`` and the drawdown is
    computed on that. Using ``cumsum`` directly would give drawdown in log units, which
    understates deep falls.
    """
    r = np.asarray(returns, dtype="float64")
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan")
    equity = np.exp(np.cumsum(r))
    peak = np.maximum.accumulate(equity)
    return float(np.max((peak - equity) / peak))


def vol_match(returns: np.ndarray | pd.Series, target_vol: float = 0.10) -> np.ndarray:
    """Rescale a return series to ``target_vol`` annualised (spec Section 7).

    An **ex-post** constant scale factor: it is not a tradable rule and the paper must say
    so. Its only job is to make drawdowns comparable between strategies that take
    different position sizes. Sharpe is unchanged by construction.
    """
    r = np.asarray(returns, dtype="float64")
    r = np.nan_to_num(r, nan=0.0)
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or sd <= VOL_FLOOR:
        return r
    return r * (target_vol / (sd * np.sqrt(TRADING_DAYS)))


def performance_metrics(
    returns: pd.Series, trades: Optional[pd.DataFrame] = None, target_vol: float = 0.10
) -> Dict[str, float]:
    """The spec Section 8 return block, raw and at matched volatility."""
    r = np.asarray(returns, dtype="float64")
    r = np.nan_to_num(r, nan=0.0)
    n = r.size
    out: Dict[str, float] = {
        "n_days": float(n),
        "total_return": float(np.expm1(np.sum(r))),
        "cagr": float(np.expm1(np.sum(r) * TRADING_DAYS / n)) if n else float("nan"),
        "ann_return": float(np.mean(r) * TRADING_DAYS) if n else float("nan"),
        "ann_vol": float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS)) if n > 1 else float("nan"),
        "sharpe": sharpe(r),
        "sortino": sortino(r),
        "max_drawdown": max_drawdown(r),
        "max_drawdown_volmatched": max_drawdown(vol_match(r, target_vol)),
    }
    if trades is not None and len(trades):
        pnl = trades["net_return"].to_numpy(dtype="float64")
        wins, losses = pnl[pnl > 0], pnl[pnl < 0]
        out.update({
            "n_trades": float(len(pnl)),
            "win_rate": float((pnl > 0).mean()),
            "avg_trade_return": float(pnl.mean()),
            "median_trade_return": float(np.median(pnl)),
            # Profit factor = gross wins / gross losses. inf when there are no losses,
            # which is a red flag worth seeing rather than a NaN that hides.
            "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.size
                             else float("inf"),
            "avg_holding_days": float(trades["holding_days"].mean()),
        })
    else:
        out.update({"n_trades": 0.0, "win_rate": float("nan"),
                    "avg_trade_return": float("nan"), "median_trade_return": float("nan"),
                    "profit_factor": float("nan"), "avg_holding_days": float("nan")})
    return out


# ----------------------------------------------------------------------------------
# Calibration metrics
# ----------------------------------------------------------------------------------


def forecast_skill(forecasts: pd.DataFrame) -> Dict[str, float]:
    """Out-of-sample R^2 and directional (sign) accuracy of the point forecast.

    Uses matured rows only (finite ``target``). R^2 is 1 - SSE/SST around the mean of
    the evaluated targets, so 0 means "no better than a constant" and negative means
    worse. Sign accuracy counts rows with a non-zero target and forecast; 0.5 is a coin.
    """
    df = forecasts.dropna(subset=["target", "y_hat"])
    y, f = df["target"].to_numpy("float64"), df["y_hat"].to_numpy("float64")
    if y.size < 2:
        return {"oos_r2": float("nan"), "sign_accuracy": float("nan"), "n_forecasts": float(y.size)}
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - f) ** 2)) / sst if sst > 0 else float("nan")
    nz = (y != 0) & (f != 0)
    acc = float(np.mean(np.sign(y[nz]) == np.sign(f[nz]))) if nz.any() else float("nan")
    return {"oos_r2": r2, "sign_accuracy": acc, "n_forecasts": float(y.size)}


def calibration_metrics(
    forecasts: pd.DataFrame, alpha: float = 0.10, by: Optional[str] = None
) -> pd.DataFrame:
    """PICP, MPIW and mean interval score, overall or grouped by a column.

    ``by="regime"`` gives the per-regime block RQ3 needs; ``by=None`` gives one row.
    Only **matured** rows (a finite target) can be scored, which is enforced here rather
    than trusted to the caller.
    """
    from .conformal import interval_score

    df = forecasts.dropna(subset=["target"]).copy()
    if df.empty:
        return pd.DataFrame()

    df["_covered"] = (df["lower"] <= df["target"]) & (df["target"] <= df["upper"])
    df["_width"] = df["upper"] - df["lower"]
    df["_score"] = [
        interval_score(t, lo, hi, alpha)
        for t, lo, hi in zip(df["target"], df["lower"], df["upper"])
    ]

    def agg(g: pd.DataFrame) -> pd.Series:
        finite = np.isfinite(g["_width"].to_numpy())
        return pd.Series({
            "n": float(len(g)),
            "picp": float(g["_covered"].mean()),
            "coverage_error": float(g["_covered"].mean() - (1.0 - alpha)),
            # MPIW over FINITE intervals only, with the infinite share reported beside
            # it. An infinite interval trivially covers, so including it would make the
            # mean width inf while silently flattering PICP. Infinities arise when a
            # Mondrian regime store is small and ACI has driven alpha to its floor:
            # the quantile needs k = ceil((n+1)(1-alpha)) <= n, which requires
            # n >= (1-alpha_min)/alpha_min = 49 at alpha_min = 0.02. Spec 5.5 sets
            # n_min_regime = 30, so the two settings are mutually inconsistent and a
            # small share of intervals cannot be certified.
            "mpiw": float(g.loc[finite, "_width"].mean()) if finite.any() else float("nan"),
            "share_infinite": float((~finite).mean()),
            "interval_score": float(np.mean(g["_score"][np.isfinite(g["_score"])])),
            "mean_alpha": float(g["alpha_t"].mean()) if "alpha_t" in g else float("nan"),
        })

    if by is None:
        return agg(df).to_frame().T
    return df.groupby(by, dropna=False).apply(agg, include_groups=False).reset_index()


def post_switch_coverage(
    forecasts: pd.DataFrame, window: int = 20, alpha: float = 0.10,
    group_cols: Sequence[str] = ("window", "pair"),
) -> Dict[str, float]:
    """Coverage in the ``window`` trading days after each regime switch (RQ3).

    The claim regime-conditional calibration makes is specifically about *recovery speed*
    after a regime change, so this slices exactly those days. A switch is any day whose
    regime label differs from the previous day's **within one pair-window**.

    ``group_cols`` is why this is not a one-liner. A results ``forecasts`` frame is
    stacked across pairs and walk-forward windows, so a naive ``regime.shift()`` over the
    whole frame treats every pair boundary as a regime change: on the synthetic run that
    reported **3,416 switches** in 9,196 rows, which is roughly one per row and obvious
    nonsense. Detecting switches inside each contiguous pair-window series and pooling
    afterwards gives the real count.
    """
    df = forecasts.dropna(subset=["target"]).copy()
    if df.empty or "regime" not in df or df["regime"].isna().all():
        return {"n_switches": 0.0, "n": 0.0, "picp": float("nan"),
                "coverage_error": float("nan")}

    keys = [c for c in group_cols if c in df.columns]
    masks: List[np.ndarray] = []
    n_switches = 0
    groups = df.groupby(keys, sort=False) if keys else [((), df)]
    for _, g in groups:
        reg = g["regime"].astype(object)
        switch = reg.ne(reg.shift()).to_numpy()
        if len(switch):
            switch[0] = False              # entering a series is not a switch
        n_switches += int(switch.sum())
        m = np.zeros(len(g), dtype=bool)
        for i in np.flatnonzero(switch):
            m[i : i + window] = True
        masks.append(m)

    mask = np.concatenate(masks) if masks else np.zeros(len(df), dtype=bool)
    df = pd.concat([g for _, g in groups]) if keys else df
    sub = df[mask]
    if sub.empty:
        return {"n_switches": float(n_switches), "n": 0.0, "picp": float("nan"),
                "coverage_error": float("nan")}
    cov = ((sub["lower"] <= sub["target"]) & (sub["target"] <= sub["upper"])).mean()
    return {"n_switches": float(n_switches), "n": float(len(sub)),
            "picp": float(cov), "coverage_error": float(cov - (1.0 - alpha))}


# ----------------------------------------------------------------------------------
# Selection metrics (RQ0 -- the headline)
# ----------------------------------------------------------------------------------


def selection_metrics(
    events: pd.DataFrame, n_boot: int = 10_000, seed: int = 42,
    cluster_col: Optional[str] = None,
) -> Dict[str, float]:
    """Accepted vs rejected counterfactual net return: the RQ0 primary result.

    Both groups are counterfactuals at ``w = 1`` under identical exit rules, so the only
    difference between them is the gate's decision. That is what makes this a clean test
    of selection skill rather than of sizing or of trading less.

    Reports mean and median for each group, a bootstrap CI on the difference of means, and
    a **Mann-Whitney U** p-value. The U test is there because trade returns are heavily
    skewed and fat-tailed; it asks whether a randomly chosen accepted trade tends to beat
    a randomly chosen rejected one, which needs no distributional assumption.

    ``cluster_col`` (e.g. a market:window id) adds a **robustness** CI,
    ``diff_ci_cluster_low/high``, from :func:`cluster_bootstrap_diff_ci`. The
    pre-registered ``diff_ci_low/high`` (spec Section 8) is unchanged and remains the one
    the M5 verdict uses.
    """
    from scipy.stats import mannwhitneyu

    if events.empty or "accepted" not in events:
        return {"n_events": 0.0}
    acc = events.loc[events["accepted"], "counterfactual_net_return"].to_numpy("float64")
    rej = events.loc[~events["accepted"], "counterfactual_net_return"].to_numpy("float64")
    acc, rej = acc[np.isfinite(acc)], rej[np.isfinite(rej)]

    out: Dict[str, float] = {
        "n_events": float(len(events)),
        "n_accepted": float(acc.size),
        "n_rejected": float(rej.size),
        "acceptance_rate": float(acc.size / (acc.size + rej.size)) if acc.size + rej.size else float("nan"),
        "rejection_rate": float(rej.size / (acc.size + rej.size)) if acc.size + rej.size else float("nan"),
        "mean_accepted": float(acc.mean()) if acc.size else float("nan"),
        "mean_rejected": float(rej.mean()) if rej.size else float("nan"),
        "median_accepted": float(np.median(acc)) if acc.size else float("nan"),
        "median_rejected": float(np.median(rej)) if rej.size else float("nan"),
        "win_rate_accepted": float((acc > 0).mean()) if acc.size else float("nan"),
        "win_rate_rejected": float((rej > 0).mean()) if rej.size else float("nan"),
    }
    if acc.size and rej.size:
        out["mean_difference"] = out["mean_accepted"] - out["mean_rejected"]
        lo, hi = bootstrap_diff_ci(acc, rej, n_boot=n_boot, seed=seed)
        out["diff_ci_low"], out["diff_ci_high"] = lo, hi
        out["diff_ci_excludes_zero"] = float(lo > 0 or hi < 0)
        try:
            out["mannwhitney_p"] = float(
                mannwhitneyu(acc, rej, alternative="two-sided").pvalue
            )
        except ValueError:
            out["mannwhitney_p"] = float("nan")
    else:
        out.update({"mean_difference": float("nan"), "diff_ci_low": float("nan"),
                    "diff_ci_high": float("nan"), "diff_ci_excludes_zero": float("nan"),
                    "mannwhitney_p": float("nan")})
    if cluster_col is not None and cluster_col in events:
        ok = np.isfinite(events["counterfactual_net_return"].to_numpy("float64"))
        ev = events[ok]
        lo, hi = cluster_bootstrap_diff_ci(
            ev["counterfactual_net_return"].to_numpy("float64"),
            ev["accepted"].to_numpy(bool), ev[cluster_col].to_numpy(),
            n_boot=n_boot, seed=seed)
        out["diff_ci_cluster_low"], out["diff_ci_cluster_high"] = lo, hi
        out["n_clusters"] = float(ev[cluster_col].nunique())
    out.update(drop_top_k_differences(acc, rej))
    return out


def drop_top_k_differences(
    accepted: np.ndarray, rejected: np.ndarray, ks: Sequence[int] = (1, 3, 5)
) -> Dict[str, float]:
    """mean(accepted) - mean(rejected) after removing the k BEST accepted trades.

    A concentration check, not a test: if the advantage of accepted trades vanishes once
    a handful of winners is removed, the "selection value" rests on those few trades.
    Keys are ``diff_drop_top{k}``; NaN when k leaves no accepted trade.
    """
    a = np.sort(np.asarray(accepted, dtype="float64"))[::-1]
    b = np.asarray(rejected, dtype="float64")
    out: Dict[str, float] = {}
    for k in ks:
        rest = a[k:]
        out[f"diff_drop_top{k}"] = (float(rest.mean() - b.mean())
                                    if rest.size and b.size else float("nan"))
    return out


def cluster_bootstrap_diff_ci(
    returns: np.ndarray, accepted: np.ndarray, clusters: np.ndarray,
    n_boot: int = 10_000, seed: int = 42, level: float = 0.95,
) -> Tuple[float, float]:
    """Cluster (block) bootstrap CI for mean(accepted) - mean(rejected).

    Resamples whole **clusters** (walk-forward windows) with replacement, keeping every
    event of a drawn cluster together, and recomputes the difference of means.

    Why: :func:`bootstrap_diff_ci` treats trades as independent, but trades in the same
    window share one fitted model, one pair set and one market spell, so their outcomes
    are correlated. Treating them as independent understates the uncertainty. Resampling
    windows keeps that dependence. The cost is fewer effective observations (about 20
    windows instead of ~1,000 events), so the interval is honest but wide.

    Vectorised: per-cluster sums and counts are computed once (``np.bincount``), and each
    bootstrap draw is a row of cluster indices, so 10,000 draws are a matrix gather.
    Draws in which either group is empty are discarded. Returns ``(nan, nan)`` with
    fewer than two clusters, where resampling cannot vary anything.
    """
    r = np.asarray(returns, dtype="float64")
    a = np.asarray(accepted, dtype=bool)
    codes, uniques = pd.factorize(pd.Series(clusters))
    g = len(uniques)
    if g < 2 or not a.any() or a.all():
        return float("nan"), float("nan")
    sum_a = np.bincount(codes, weights=np.where(a, r, 0.0), minlength=g)
    cnt_a = np.bincount(codes, weights=a.astype(float), minlength=g)
    sum_r = np.bincount(codes, weights=np.where(a, 0.0, r), minlength=g)
    cnt_r = np.bincount(codes, weights=(~a).astype(float), minlength=g)
    idx = np.random.default_rng(seed).integers(0, g, size=(n_boot, g))
    na, nr = cnt_a[idx].sum(axis=1), cnt_r[idx].sum(axis=1)
    keep = (na > 0) & (nr > 0)
    diffs = sum_a[idx].sum(axis=1)[keep] / na[keep] - sum_r[idx].sum(axis=1)[keep] / nr[keep]
    half = (1.0 - level) / 2.0
    return float(np.quantile(diffs, half)), float(np.quantile(diffs, 1.0 - half))


def bootstrap_diff_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 42,
    level: float = 0.95,
) -> Tuple[float, float]:
    """Percentile bootstrap CI for ``mean(a) - mean(b)``, resampling each group i.i.d.

    Plain (non-block) resampling is right **here** and wrong for daily returns: these are
    individual trade outcomes at different times on different pairs, not a time series, so
    the i.i.d. assumption is defensible. Daily return differences get
    :func:`block_bootstrap_ci` instead.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    if a.size == 0 or b.size == 0:
        return float("nan"), float("nan")
    ia = rng.integers(0, a.size, size=(n_boot, a.size))
    ib = rng.integers(0, b.size, size=(n_boot, b.size))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    half = (1.0 - level) / 2.0
    return float(np.quantile(diffs, half)), float(np.quantile(diffs, 1.0 - half))


def block_bootstrap_ci(
    diff: np.ndarray | pd.Series, block: int = 21, n_boot: int = 10_000,
    seed: int = 42, level: float = 0.95,
) -> Tuple[float, float, float]:
    """Moving-block bootstrap CI for the mean of a **daily** return difference series.

    Signature matches spec Section 8. Returns ``(mean, ci_low, ci_high)``.

    Why blocks: a strategy holds positions for days, so consecutive daily returns are
    correlated. Resampling single days would destroy that dependence and shrink the
    interval, inventing significance. Blocks of ``block=21`` days (about a trading month)
    keep the local correlation structure inside each resampled block.

    Implementation: draw ``ceil(n/block)`` block start positions, concatenate, truncate to
    ``n``. Overlapping (moving) blocks rather than disjoint ones, so every observation can
    appear in a block regardless of where the series happens to start.
    """
    d = np.asarray(diff, dtype="float64")
    d = d[np.isfinite(d)]
    n = d.size
    if n < block * 2:
        return float(d.mean()) if n else float("nan"), float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    max_start = n - block
    starts = rng.integers(0, max_start + 1, size=(n_boot, n_blocks))
    # offsets broadcast to (n_boot, n_blocks, block) -> flatten to a full resample
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    half = (1.0 - level) / 2.0
    return (float(d.mean()), float(np.quantile(means, half)),
            float(np.quantile(means, 1.0 - half)))


def gate_verdict(
    mean_differences: Sequence[float], pooled_ci_excludes_zero: bool, above_placebo: bool
) -> str:
    """The M5 GO / WEAK / NO-GO decision, exactly as spec Section 10 states it.

    * ``GO``    -- accepted-minus-rejected mean positive in EVERY market, the pooled CI
                   excludes zero, AND A3 is above the placebo median.
    * ``WEAK``  -- positive everywhere and above the placebo, but the CI includes zero.
    * ``NO-GO`` -- any market not positive, OR A3 at/below the placebo median.

    The placebo condition sits in WEAK too: the spec lists "A3 <= placebo" as a NO-GO
    trigger on its own, so a gate that loses to random abstention cannot be WEAK however
    its means look. A NaN difference (e.g. no accepted trades) is not positive.
    Returns just the label; the caller prints the explanation.
    """
    diffs = list(mean_differences)
    all_positive = bool(diffs) and all(np.isfinite(d) and d > 0 for d in diffs)
    if not all_positive or not above_placebo:
        return "NO-GO"
    return "GO" if pooled_ci_excludes_zero else "WEAK"


def placebo_percentile(actual: float, placebo_values: Sequence[float]) -> float:
    """Where ``actual`` sits inside the placebo distribution, as a percentile in [0, 100].

    Spec Section 8 asks for A3's percentile within the 200-seed placebo Sharpe
    distribution. 50 means A3 is exactly average among random gates with the same
    rejection rate -- i.e. the gate's selection adds nothing.
    """
    v = np.asarray(list(placebo_values), dtype="float64")
    v = v[np.isfinite(v)]
    if v.size == 0 or not np.isfinite(actual):
        return float("nan")
    return float((v < actual).mean() * 100.0)
