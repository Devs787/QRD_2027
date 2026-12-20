"""Pair selection inside one formation window (spec 5.2, milestone M2).

Ported from ``select_pairs`` / ``benjamini_hochberg`` in the prototype. What changed, per
the porting map (spec 4.1):

* runs **per walk-forward window** instead of once for the whole sample, so beta is
  re-estimated every 126 days instead of going stale for six years;
* adds the **half-life** filter (2..60 days) and the **beta-stability** filter (CV <= 0.30);
* ranking is the spec's: p-value ascending, ties broken by correlation descending (the
  prototype used an ad-hoc ``-log10(q) + rho`` score);
* K = 10 non-overlapping pairs.

Only formation-window rows are ever passed in. The function has no way to see the trading
window, which is the structural guarantee behind "no look-ahead in pair selection".

Why the candidate table is a ``DataFrame`` and the per-pair record a ``dict``: each
candidate is built once, as a flat row of ~15 named scalars, and a ``dict`` is the
cheapest thing to accumulate in a loop (no index bookkeeping, no reallocation). The list
of dicts becomes a DataFrame in one call at the end — building a DataFrame row by row
would reallocate on every append. The DataFrame is then the right structure for the final
steps because they are table operations: BH adjustment over a column, a multi-key sort,
and a report written to CSV.

Why ``used`` is a ``set``: the non-overlap walk asks "has this ticker been taken?"
thousands of times, and set membership is O(1) against O(n) for a list.
"""

from __future__ import annotations

import itertools
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

from .config import Config

LOG = logging.getLogger(__name__)

# Columns of the candidate table, declared once so the empty-result DataFrame has the
# same schema as a populated one (downstream code can then always rely on the columns).
CANDIDATE_COLUMNS: Tuple[str, ...] = (
    "stock_a", "stock_b", "correlation", "coint_stat", "coint_pvalue", "coint_qvalue",
    "alpha", "beta", "half_life", "beta_cv", "n_obs", "rank", "selected", "reject_reason",
)


# ----------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values). Ported unchanged.

    Why it is needed: screening ~3,000 candidate pairs at a 5% threshold would admit
    ~150 pairs by chance alone even if nothing were cointegrated. BH controls the false
    *discovery rate* instead of the per-test error rate.

    The implementation is pure NumPy array work. ``np.minimum.accumulate`` on the
    reversed array enforces monotonicity (a q-value may never be smaller than that of a
    larger p-value), which is the step most hand-written versions get wrong.
    """
    p = np.asarray(p_values, dtype="float64")
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out = np.empty(n, dtype="float64")
    out[order] = adjusted          # scatter back to the original order
    return out


def hedge_ratio(log_a: np.ndarray, log_b: np.ndarray) -> Tuple[float, float]:
    """OLS ``a = alpha + beta*b + eps`` on log prices; returns ``(alpha, beta)``.

    Log prices, not levels: the spread the strategy trades is defined on logs (spec 5.3),
    and beta then reads as an elasticity, so it is scale-free and comparable across pairs
    whose share prices differ by orders of magnitude.

    ``sm.add_constant`` prepends the intercept column. The intercept is kept (``trend="c"``
    in the cointegration test matches) because two log price series are almost never at
    the same level, and forcing alpha = 0 would push that level difference into the spread
    as a constant offset, wrecking the z-score.
    """
    X = sm.add_constant(np.asarray(log_b, dtype="float64"))
    fit = sm.OLS(np.asarray(log_a, dtype="float64"), X).fit()
    return float(fit.params[0]), float(fit.params[1])


def half_life(spread: np.ndarray) -> float:
    """Mean-reversion half-life in days, from ``ds_t = lambda*s_{t-1} + c`` (spec 5.2.4).

    If ``lambda < 0`` the spread pulls back toward its mean and
    ``HL = -ln 2 / lambda``; otherwise there is no mean reversion and the half-life is
    infinite. ``np.inf`` is returned rather than NaN so that a range comparison
    (``2 <= HL <= 60``) simply evaluates to False instead of propagating a NaN.

    This is the discrete Ornstein-Uhlenbeck estimate: with ``s_t = phi*s_{t-1} + eta``,
    ``lambda = phi - 1``, so ``-ln2/lambda`` approximates ``-ln2/ln(phi)``. The two agree
    to within a few percent for the phi values of interest, which is why the spec's test
    allows +-30%.
    """
    s = np.asarray(spread, dtype="float64")
    if s.size < 10:
        return float("inf")
    lagged = s[:-1]
    delta = np.diff(s)
    X = sm.add_constant(lagged)
    try:
        lam = float(sm.OLS(delta, X).fit().params[1])
    except Exception as exc:   # noqa: BLE001 - a singular design just means "no signal"
        LOG.debug("half_life OLS failed (%s); treating as no mean reversion",
                  type(exc).__name__)
        return float("inf")
    if not np.isfinite(lam) or lam >= 0.0:
        return float("inf")
    return float(-np.log(2.0) / lam)


def beta_stability_cv(log_a: np.ndarray, log_b: np.ndarray, n_blocks: int = 4,
                      beta_full: float | None = None, ddof: int = 1) -> float:
    """Coefficient of variation of beta re-estimated on ``n_blocks`` equal sub-periods.

    Why this filter exists: Engle-Granger can pass on a pair whose hedge ratio drifted
    steadily through the formation window. Trading such a pair with a single frozen beta
    means trading a spread that is not the one that tested stationary. ``CV = std/|mean
    beta|`` is scale-free, so one threshold (0.30) works for every pair.

    ``np.array_split`` is used rather than ``np.split`` because it tolerates a length that
    is not divisible by ``n_blocks`` — 504 / 4 is exact, but a short final window is not.
    """
    a = np.asarray(log_a, dtype="float64")
    b = np.asarray(log_b, dtype="float64")
    if a.size < n_blocks * 20:
        return float("inf")
    betas: List[float] = []
    for ablk, bblk in zip(np.array_split(a, n_blocks), np.array_split(b, n_blocks)):
        try:
            betas.append(hedge_ratio(ablk, bblk)[1])
        except Exception as exc:   # noqa: BLE001
            LOG.debug("block beta OLS failed (%s); pair is unstable by definition",
                      type(exc).__name__)
            return float("inf")
    arr = np.asarray(betas, dtype="float64")
    if not np.all(np.isfinite(arr)):
        return float("inf")
    denom = abs(float(beta_full)) if beta_full is not None else abs(float(arr.mean()))
    if denom < 1e-12:
        return float("inf")
    return float(arr.std(ddof=ddof) / denom)


def spread_series(log_a: np.ndarray, log_b: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """``s = a - beta*b - alpha`` (spec 5.3), with alpha and beta frozen from selection."""
    return np.asarray(log_a, dtype="float64") - beta * np.asarray(log_b, dtype="float64") - alpha


# ----------------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------------


def _correlation_matrix(formation_prices: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Pearson correlation of daily log returns, computed in one shot.

    The pre-filter the spec mandates ("pre-filter by correlation before running the
    cointegration test, much faster"). One ``DataFrame.corr()`` call is a single BLAS
    matrix product; testing 3,081 pairs for cointegration first would take minutes per
    window, and correlation discards most of them in milliseconds.
    """
    rets = np.log(formation_prices).diff().dropna(how="all")
    return rets.corr(min_periods=max(60, len(rets) // 4))


def select_pairs(
    formation_prices: pd.DataFrame,
    cfg: Config,
    window_label: str = "",
) -> pd.DataFrame:
    """Run the full spec-5.2 screen on one formation window.

    ``formation_prices`` must contain **only** formation-window rows.

    Returns the full candidate table — every pair that cleared the correlation
    pre-filter, with its diagnostics, its rank, a ``selected`` flag and, for rejects, the
    reason. Returning rejects too (rather than only the K winners) is what makes
    ``pairs_report.py`` able to say *why* a window produced fewer than K pairs, which the
    spec's M2 report asks for.
    """
    pcfg = cfg.pairs
    tickers = list(formation_prices.columns)
    log_prices = np.log(formation_prices)
    corr = _correlation_matrix(formation_prices)
    hl_lo, hl_hi = pcfg.half_life_range

    rows: List[Dict[str, object]] = []
    n_pairs_total = 0
    n_corr_pass = 0

    for a, b in itertools.combinations(tickers, 2):
        n_pairs_total += 1
        rho = corr.at[a, b] if (a in corr.index and b in corr.columns) else np.nan
        if not np.isfinite(rho) or rho < pcfg.min_corr:
            continue                      # cheap filter first; rejects are not recorded
        n_corr_pass += 1

        la = log_prices[a].to_numpy()
        lb = log_prices[b].to_numpy()

        rec: Dict[str, object] = {
            "stock_a": a, "stock_b": b, "correlation": float(rho),
            "n_obs": int(len(la)), "selected": False, "reject_reason": "",
            "coint_stat": np.nan, "coint_pvalue": np.nan, "coint_qvalue": np.nan,
            "alpha": np.nan, "beta": np.nan, "half_life": np.nan, "beta_cv": np.nan,
            "rank": np.nan,
        }

        # 2. hedge ratio; require beta > 0 (a negative beta is not a hedge, it is a
        #    doubled-up directional bet on two negatively related names).
        try:
            alpha, beta = hedge_ratio(la, lb)
        except Exception as exc:          # noqa: BLE001
            rec["reject_reason"] = f"ols_failed:{type(exc).__name__}"
            rows.append(rec)
            continue
        rec["alpha"], rec["beta"] = alpha, beta
        if not np.isfinite(beta) or beta <= 0.0:
            rec["reject_reason"] = "beta<=0"
            rows.append(rec)
            continue

        # 3. Engle-Granger cointegration on the log prices.
        try:
            stat, pval, _ = coint(la, lb, trend="c", autolag="aic")
        except Exception as exc:          # noqa: BLE001
            rec["reject_reason"] = f"coint_failed:{type(exc).__name__}"
            rows.append(rec)
            continue
        rec["coint_stat"], rec["coint_pvalue"] = float(stat), float(pval)

        # 4. half-life of the frozen-beta spread.
        hl = half_life(spread_series(la, lb, alpha, beta))
        rec["half_life"] = hl

        # 5. beta stability across sub-periods.
        cv = beta_stability_cv(la, lb, pcfg.beta_blocks, beta_full=beta)
        rec["beta_cv"] = cv

        rows.append(rec)

    if not rows:
        LOG.warning("%s: no pair cleared the correlation pre-filter (rho >= %.2f)",
                    window_label, pcfg.min_corr)
        return pd.DataFrame(columns=list(CANDIDATE_COLUMNS))

    table = pd.DataFrame(rows)

    # BH q-values over every pair that actually got a p-value. Computed before the
    # p-value filter, since BH needs the whole family of tests to be meaningful.
    has_p = table["coint_pvalue"].notna()
    table.loc[has_p, "coint_qvalue"] = benjamini_hochberg(
        table.loc[has_p, "coint_pvalue"].to_numpy()
    )

    # Record a reason for each remaining reject, in filter order, so the report can
    # attribute shortfalls. np.where-style chained assignment keeps this vectorised.
    crit = "coint_qvalue" if pcfg.use_bh else "coint_pvalue"
    blank = table["reject_reason"] == ""
    table.loc[blank & table["coint_pvalue"].isna(), "reject_reason"] = "no_pvalue"
    blank = table["reject_reason"] == ""
    table.loc[blank & (table[crit] > pcfg.pvalue_max), "reject_reason"] = (
        f"{crit}>{pcfg.pvalue_max}"
    )
    blank = table["reject_reason"] == ""
    bad_hl = ~table["half_life"].between(hl_lo, hl_hi)
    table.loc[blank & bad_hl, "reject_reason"] = f"half_life_outside[{hl_lo},{hl_hi}]"
    blank = table["reject_reason"] == ""
    table.loc[blank & (table["beta_cv"] > pcfg.beta_cv_max), "reject_reason"] = (
        f"beta_cv>{pcfg.beta_cv_max}"
    )

    eligible = table[table["reject_reason"] == ""].copy()

    # 6. Rank: p-value ascending, ties broken by correlation descending (spec 5.2.6).
    #    kind="mergesort" is a *stable* sort, so the tie-break order is reproducible
    #    rather than dependent on NumPy's quicksort pivot choices.
    eligible = eligible.sort_values(
        ["coint_pvalue", "correlation"], ascending=[True, False], kind="mergesort"
    )
    eligible["rank"] = np.arange(1, len(eligible) + 1)

    # Walk the ranking, keeping pairs that do not reuse a ticker, until K.
    used: set[str] = set()
    chosen: List[int] = []
    for i, row in eligible.iterrows():
        if row["stock_a"] in used or row["stock_b"] in used:
            continue
        chosen.append(i)
        used.update((str(row["stock_a"]), str(row["stock_b"])))
        if len(chosen) >= pcfg.K:
            break

    table["rank"] = np.nan
    table.loc[eligible.index, "rank"] = eligible["rank"]
    table.loc[chosen, "selected"] = True
    overlap_rejects = eligible.index.difference(chosen)
    table.loc[overlap_rejects, "reject_reason"] = "ticker_reused_or_beyond_K"

    n_sel = len(chosen)
    if n_sel < pcfg.K:
        LOG.warning("%s: SHORTFALL %d/%d pairs (eligible=%d, corr_pass=%d/%d)",
                    window_label, n_sel, pcfg.K, len(eligible), n_corr_pass, n_pairs_total)
    else:
        LOG.info("%s: selected %d pairs (eligible=%d, corr_pass=%d/%d)",
                 window_label, n_sel, len(eligible), n_corr_pass, n_pairs_total)

    return table.reset_index(drop=True)


def selected_pairs(table: pd.DataFrame) -> pd.DataFrame:
    """The ``selected`` rows only, in rank order — what the backtest actually trades."""
    if table.empty:
        return table
    out = table[table["selected"]].sort_values("rank", kind="mergesort")
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------------
# Cache validity (results/pairs/<market>/W<nn>.csv + W<nn>.key)
# ----------------------------------------------------------------------------------

#: Bump this whenever ``select_pairs`` changes in a way that changes its output (a new
#: filter, a different ranking, a new column). It is part of every cache key, so a bump
#: invalidates every cached table at once. This is a code version, not a setting, so it
#: lives here rather than in configs/*.yaml.
PAIR_SELECTION_VERSION = 1


def pair_cache_key(formation_prices: pd.DataFrame, cfg: Config) -> str:
    """SHA-256 fingerprint of everything that determines one window's candidate table.

    The table is a pure function of (formation prices, ``cfg.pairs``, the selection
    code), so the key hashes exactly those three:

    * the **formation prices themselves**, values and dates -- not the config's data
      dates or the CSV checksum. Hashing the slice that ``select_pairs`` actually sees
      covers a re-download, a cleaning-rule change, a window-grid change and a ticker
      drop in one go, with nothing to forget;
    * every field of ``cfg.pairs`` (``min_corr``, ``pvalue_max``, ``use_bh``, ...);
    * :data:`PAIR_SELECTION_VERSION`.

    Why this exists: the cache used to be trusted whenever the file existed, so changing
    ``min_corr`` and re-running silently reused the old pairs.
    """
    import dataclasses
    import hashlib
    import json

    h = hashlib.sha256()
    h.update(f"v{PAIR_SELECTION_VERSION}".encode())
    h.update(json.dumps(dataclasses.asdict(cfg.pairs), sort_keys=True, default=list).encode())
    h.update(",".join(map(str, formation_prices.columns)).encode())
    h.update(pd.util.hash_pandas_object(formation_prices, index=True).to_numpy().tobytes())
    return h.hexdigest()


def read_cached_pair_table(csv_path, key: str) -> Tuple[Optional[pd.DataFrame], str]:
    """Return ``(table, status)`` with status ``"ok"``, ``"missing"`` or ``"stale"``.

    ``stale`` means the CSV exists but its sidecar ``.key`` is absent (written before
    keys existed, or the write was interrupted) or records a different key. Only an
    ``ok`` table is returned; a stale one is never handed back, so it cannot be used.
    """
    from pathlib import Path

    csv_path = Path(csv_path)
    if not csv_path.exists():
        return None, "missing"
    key_path = csv_path.with_suffix(".key")
    if not key_path.exists() or key_path.read_text(encoding="utf-8").strip() != key:
        return None, "stale"
    return pd.read_csv(csv_path), "ok"


def write_cached_pair_table(csv_path, table: pd.DataFrame, key: str) -> None:
    """Write the table, THEN its key: an interrupted write leaves a keyless (stale) CSV."""
    from pathlib import Path

    csv_path = Path(csv_path)
    key_path = csv_path.with_suffix(".key")
    if key_path.exists():
        key_path.unlink()
    table.to_csv(csv_path, index=False)
    key_path.write_text(key + "\n", encoding="utf-8")
