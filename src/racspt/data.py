"""Price download, caching, cleaning and checksums (milestone M1).

Ported from ``download_prices`` in ``prototype/rac_spt_prototype.py``, with the four
additions the spec's porting map (Section 4.1) asks for: a CSV cache, a SHA-256 of that
cache, cleaning rules (forward-fill gaps of at most 3 days, *never* back-fill) and the
market-index series.

**Central data structure: one wide ``pandas.DataFrame``** indexed by date, one column per
ticker, holding adjusted closes.

Why a wide DataFrame rather than, say, a dict of per-ticker Series or a long
(date, ticker, price) table?

* Pair maths is *column algebra*: ``np.log(df[i]) - beta * np.log(df[j])`` is one
  vectorised expression. A dict of Series would need manual index alignment on every
  operation; a long table would need a groupby or pivot each time.
* The walk-forward loop slices by position: ``df.iloc[start:start + 504]`` is the
  formation window. A DataFrame's single shared ``DatetimeIndex`` guarantees that every
  ticker in that slice covers exactly the same calendar days — which is precisely the
  alignment bug that produces silent look-ahead when each series carries its own index.
* The cointegration screen needs every (i, j) combination. With a shared index the
  pre-filter is one ``df.pct_change().corr()`` call instead of O(n²) hand-aligned joins.

Why ``float64`` everywhere and NumPy arrays inside the numeric helpers: ``statsmodels``
and ``scikit-learn`` both copy to ``float64`` C-contiguous arrays internally, so handing
them anything else just buys a hidden conversion.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)

# yfinance is imported lazily inside the download helpers so that the offline parts of
# the package (synthetic data, tests) never need the network library loaded.


# ----------------------------------------------------------------------------------
# Checksums and cache I/O
# ----------------------------------------------------------------------------------


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 of a file, read in 1 MiB chunks.

    Chunked so a 50 MB CSV is never fully resident in memory; ``hashlib`` objects are
    incremental by design. Recorded in ``README.md`` so that a reviewer re-running the
    code offline can prove they have byte-identical inputs (spec Section 11).
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_panel(df: pd.DataFrame, path: str | Path) -> str:
    """Write a price panel to CSV (ISO dates, full float precision) and hash it.

    ``float_format="%.10f"`` is deliberate: the default CSV writer uses repr-style
    round-tripping, which is fine, but fixing the format makes the file — and therefore
    the SHA-256 — stable across pandas versions.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out.index.name = "Date"
    out.to_csv(path, date_format="%Y-%m-%d", float_format="%.10f")
    return sha256_file(path)


def load_panel(path: str | Path) -> pd.DataFrame:
    """Read a cached panel back, parsing the first column as the DatetimeIndex."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "Date"
    return df.sort_index().astype("float64")


# ----------------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------------


def download_prices(
    tickers: Sequence[str],
    start: str,
    end: str,
    batch_size: int = 40,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Download adjusted closes for ``tickers`` into one wide DataFrame.

    Ported from the prototype. Differences: batching, and the column layout is handled
    for both yfinance shapes.

    yfinance returns a *MultiIndex* column frame (field, ticker) for several tickers but
    a flat frame for one, so the shape must be normalised before anything downstream
    touches it. ``auto_adjust=True`` makes ``Close`` the split- and dividend-adjusted
    close, which is what a return series must be built from — using raw closes would put
    a fake -X% return on every ex-dividend and split date.

    Batching exists because Yahoo silently truncates or rate-limits very wide requests;
    100-ticker universes are reliably fetched in chunks of ~40.
    """
    import yfinance as yf  # local import: keeps the network dep out of offline paths

    tickers = list(dict.fromkeys(tickers))  # de-duplicate, preserve order
    if not tickers:
        raise ValueError("download_prices: empty ticker list")

    frames: List[pd.DataFrame] = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        LOG.info("downloading %d/%d: %s ...", i + len(batch), len(tickers), batch[0])
        raw = yf.download(
            batch,
            start=start,
            end=end,
            progress=False,
            auto_adjust=auto_adjust,
            threads=True,
        )
        if raw.empty:
            LOG.warning("batch starting at %s returned nothing", batch[0])
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"]
        else:  # single ticker: flat columns
            close = raw[["Close"]].rename(columns={"Close": batch[0]})
        frames.append(close)

    if not frames:
        raise RuntimeError("download_prices: every batch came back empty")

    # axis=1 concat aligns on the DatetimeIndex (an outer join), so tickers with
    # different listing dates line up on a shared calendar with NaNs where absent.
    panel = pd.concat(frames, axis=1).sort_index().astype("float64")
    panel.index = pd.DatetimeIndex(panel.index).tz_localize(None).normalize()
    panel.index.name = "Date"
    return panel.loc[:, [t for t in tickers if t in panel.columns]]


def download_index(symbol: str, start: str, end: str) -> pd.Series:
    """Download one index close series (``^NSEI`` / ``^GSPC``) as a named Series.

    A Series, not a one-column DataFrame: the index is a single variable used to build
    the market features (5-day return, 20-day realised vol) and the HMM observations, so
    the extra axis would only ever be squeezed away.
    """
    panel = download_prices([symbol], start=start, end=end)
    series = panel.iloc[:, 0].astype("float64")
    series.name = symbol
    return series


# ----------------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------------


@dataclass
class CleaningReport:
    """What cleaning did, so a run can print and archive it.

    A mutable dataclass (not frozen): it is filled in as cleaning proceeds. It exists
    because "we dropped some tickers" is a disclosure the paper must make (spec 6.5),
    and a function that only returns a cleaned frame loses that information.
    """

    n_rows_in: int = 0
    n_rows_out: int = 0
    n_tickers_in: int = 0
    n_tickers_out: int = 0
    # default_factory, not `= {}`: a mutable default on a dataclass would be SHARED by
    # every instance, so two markets' reports would silently merge their drop lists.
    dropped: Dict[str, str] = field(default_factory=dict)  # ticker -> reason
    filled_cells: int = 0

    def to_text(self) -> str:
        lines = [
            f"rows    : {self.n_rows_in} -> {self.n_rows_out}",
            f"tickers : {self.n_tickers_in} -> {self.n_tickers_out}",
            f"forward-filled cells: {self.filled_cells}",
            f"dropped : {len(self.dropped)}",
        ]
        lines += [f"    {t:<16s} {why}" for t, why in sorted(self.dropped.items())]
        return "\n".join(lines)


def clean_panel(
    df: pd.DataFrame,
    max_missing_frac: float = 0.02,
    ffill_limit: int = 3,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Apply the spec's data-hygiene rules (6.5) and report what happened.

    Order matters, and each step has a no-look-ahead reason:

    1. Drop rows where *every* ticker is NaN — non-trading days Yahoo emits for one
       market's holidays when the batch spans exchanges.
    2. Drop a ticker missing more than ``max_missing_frac`` of the days (default 2%).
       Done *before* filling, so a thinly traded stock cannot be rescued by filling.
    3. Forward-fill gaps of at most ``ffill_limit`` days. Forward-fill carries the *last
       known* price forward, which is information available at the time — so it is
       legitimate. ``bfill`` would copy a *future* price backwards: that is look-ahead,
       and the spec forbids it outright.
    4. Drop any row that still has a NaN (a leading row before some ticker's first
       trade, or a gap longer than the limit). Dropping rows rather than tickers here
       keeps the universe wide; it only costs a short burn-in at the start.
    """
    report = CleaningReport(n_rows_in=len(df), n_tickers_in=df.shape[1])
    work = df.copy()

    work = work.dropna(how="all")

    missing_frac = work.isna().mean(axis=0)
    too_sparse = missing_frac[missing_frac > max_missing_frac]
    for ticker, frac in too_sparse.items():
        report.dropped[str(ticker)] = f"missing {frac:.2%} > {max_missing_frac:.2%}"
    work = work.drop(columns=list(too_sparse.index))

    all_nan = [c for c in work.columns if work[c].isna().all()]
    for c in all_nan:
        report.dropped[str(c)] = "no data at all"
    work = work.drop(columns=all_nan)

    before = int(work.isna().sum().sum())
    work = _ffill_short_gaps(work, ffill_limit)   # never bfill
    report.filled_cells = before - int(work.isna().sum().sum())

    work = work.dropna(how="any")

    non_positive = [c for c in work.columns if (work[c] <= 0).any()]
    for c in non_positive:
        report.dropped[str(c)] = "non-positive price (log price undefined)"
    work = work.drop(columns=non_positive)

    report.n_rows_out = len(work)
    report.n_tickers_out = work.shape[1]
    return work, report


def _ffill_short_gaps(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Forward-fill only those NaN runs whose length is at most ``limit``.

    ``DataFrame.ffill(limit=3)`` is *not* this rule: given a 5-day gap it fills the
    first 3 days and leaves 2, so it half-fills gaps the spec says to reject outright
    ("forward-fill gaps <= 3 days"). The difference does not change the final cleaned
    panel — any row with a surviving NaN is dropped a step later — but it does change
    what gets *reported* as filled, and the paper's data-hygiene paragraph quotes that
    number. Implementing the rule literally keeps the disclosure honest.

    Implementation: a NaN run is identified by labelling each maximal block of equal
    "is-NaN" values. ``ne(shift()).cumsum()`` is the standard vectorised run-length
    idiom — it increments a counter every time the value changes, giving each run a
    distinct integer id, so ``groupby(id).transform("size")`` is the run's length. This
    is O(n) per column and stays in pandas/NumPy rather than looping in Python.
    """
    out = df.copy()
    for col in out.columns:
        isna = out[col].isna()
        if not isna.any():
            continue
        run_id = isna.ne(isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("size")
        fillable = isna & (run_len <= limit)
        # Fill everything, then restore the NaNs that belong to over-long runs.
        filled = out[col].ffill()
        out[col] = out[col].where(~fillable, filled)
    return out


def log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Daily log returns, ``ln(P_t / P_{t-1})``.

    Log returns are used throughout (spec 6.1) because they are additive over time and
    because the spread ``s = ln P_i - beta ln P_j`` is defined on log prices, so the
    long-spread return is exactly ``(r_a - beta r_b) / (1 + |beta|)``.
    The first row is NaN by construction and is dropped by the caller.
    """
    return np.log(prices).diff()


def realised_vol(returns: pd.Series, window: int = 20, annualise: bool = False) -> pd.Series:
    """Rolling standard deviation of returns, optionally annualised by sqrt(252).

    ``min_periods=window`` is the no-look-ahead-adjacent detail: pandas would otherwise
    emit a value computed from 3 observations at the start of the sample, which is not
    the quantity the spec defines.
    """
    out = returns.rolling(window, min_periods=window).std()
    return out * np.sqrt(252.0) if annualise else out


# ----------------------------------------------------------------------------------
# Top-level: cache-first loading
# ----------------------------------------------------------------------------------


def load_or_download(
    tickers: Sequence[str],
    start: str,
    end: str,
    cache: str | Path,
    force: bool = False,
) -> Tuple[pd.DataFrame, str, bool]:
    """Return ``(panel, sha256, from_cache)``, downloading only when needed.

    Cache-first is what makes the project reproducible offline (spec Section 3): once
    ``data/raw/india.csv`` exists with its hash in the README, every later run — and any
    reviewer's run — reads the identical bytes instead of whatever Yahoo serves today.
    Yahoo quietly restates history, so re-downloading mid-project would change results
    under you.
    """
    cache = Path(cache)
    if cache.exists() and not force:
        panel = load_panel(cache)
        return panel, sha256_file(cache), True
    panel = download_prices(tickers, start=start, end=end)
    digest = save_panel(panel, cache)
    return panel, digest, False


def load_or_download_index(
    symbol: str, start: str, end: str, cache: str | Path, force: bool = False
) -> Tuple[pd.Series, str, bool]:
    """Same cache-first logic for the index series."""
    cache = Path(cache)
    if cache.exists() and not force:
        panel = load_panel(cache)
        series = panel.iloc[:, 0]
        series.name = panel.columns[0]
        return series, sha256_file(cache), True
    series = download_index(symbol, start=start, end=end)
    digest = save_panel(series.to_frame(), cache)
    return series, digest, False


def describe_panel(df: pd.DataFrame, name: str = "panel") -> str:
    """One-paragraph summary printed by the M1 scripts (shape, range, NaN count)."""
    if df.empty:
        return f"{name}: EMPTY"
    return (
        f"{name}: shape={df.shape}  "
        f"{df.index[0].date()} .. {df.index[-1].date()}  "
        f"NaNs={int(df.isna().sum().sum())}"
    )


def align_index_to_panel(index: pd.Series, panel: pd.DataFrame) -> pd.Series:
    """Put the market index on the stock panel's trading calendar.

    Why this is needed: Yahoo's ``^NSEI`` history is missing 13 days on which the NIFTY
    constituents themselves traded (1 Jan 2014, some muhurat/special sessions, a few
    holiday-calendar quirks). Left unaligned, every market feature and every HMM
    observation would silently carry a NaN on those days, and ``dropna`` would delete
    otherwise perfectly good trading days from the backtest.

    The fix is a reindex onto the panel's dates followed by a forward fill: on a day with
    no index print, the last published index level is the only value an observer actually
    had at that close. That is past information, so it is not look-ahead. Any remaining
    leading NaN (panel starting before the index's first print) is left as NaN for the
    caller to drop — filling it would require a future value.
    """
    aligned = index.reindex(panel.index).ffill()
    aligned.name = index.name
    return aligned


def trim_to_common_calendar(
    panel: pd.DataFrame, index: pd.Series
) -> Tuple[pd.DataFrame, pd.Series]:
    """Restrict a panel and its market index to dates both of them cover.

    Why: the India panel starts 2014-01-01 but ``^NSEI``'s first print is 2014-01-02, so
    ``align_index_to_panel`` leaves exactly one leading NaN -- it cannot be forward-filled
    without a value to carry, and back-filling it would be look-ahead. One NaN day sounds
    harmless, but it would silently become a NaN in ``mkt_return_5`` and ``mkt_vol_20``
    for the first 20 rows, and those rows would then be dropped by the feature builder at
    a *different* point for every pair, so the formation windows would no longer align
    across pairs.

    Trimming once, up front, makes every pair see the same calendar. The forward fill in
    ``align_index_to_panel`` still handles interior gaps (the 13 days where NIFTY
    constituents traded but the index has no print).

    Returns ``(panel, aligned_index)`` on the shared calendar.
    """
    start = max(panel.index[0], index.index[0])
    end = min(panel.index[-1], index.index[-1])
    panel_t = panel.loc[start:end]
    index_t = align_index_to_panel(index.loc[:end], panel_t)
    n_nan = int(index_t.isna().sum())
    if n_nan:
        raise ValueError(
            f"index still has {n_nan} NaNs after trimming to {start.date()}..{end.date()}"
        )
    if len(panel_t) < len(panel):
        LOG.info("trimmed %d row(s) so the panel and index share a calendar",
                 len(panel) - len(panel_t))
    return panel_t, index_t


@dataclass(frozen=True)
class Market:
    """Everything a milestone needs about one market, loaded once, consistently.

    This type exists because of a bug class, not for tidiness. Before it, three callers
    each did "load panel, clean it, align the index" in their own order, and one of them
    skipped the calendar trim -- so ``pairs_report.py`` cut its window grid on 3183 rows
    while the foundation check cut its on 3182, and the two disagreed about which days
    belonged to which window. Pair selection would then have been computed for windows
    the backtest never traded.

    One frozen object from one function makes that impossible: there is a single
    definition of "the India data", and every milestone gets the identical thing.
    """

    name: str
    panel: pd.DataFrame          # cleaned, trimmed adjusted closes (dates x tickers)
    index: pd.Series             # market index on the panel's exact calendar
    report: "CleaningReport"
    panel_sha: str
    index_sha: str
    n_trimmed: int

    def describe(self) -> str:
        return (
            f"{self.name}: panel {self.panel.shape} "
            f"{self.panel.index[0].date()}..{self.panel.index[-1].date()}, "
            f"index {self.index.name}, trimmed {self.n_trimmed} row(s), "
            f"dropped {len(self.report.dropped)} ticker(s)"
        )


def load_market(cfg) -> Market:
    """The single entry point for a market's data. Every milestone must use this.

    Order matters and is fixed here once:

    1. read the cached panel (never re-download mid-project: Yahoo restates history);
    2. clean it (drop sparse tickers, forward-fill short gaps, never back-fill);
    3. trim panel and index to their shared calendar, so one calendar defines the
       window grid for every milestone.

    Returns a frozen :class:`Market`. The SHA-256 of each cached file travels with it so
    a results folder can record exactly which bytes produced it.
    """
    panel = load_panel(cfg.data.cache)
    panel, report = clean_panel(
        panel, max_missing_frac=cfg.data.max_missing_frac, ffill_limit=cfg.data.ffill_limit
    )
    raw_index = load_panel(cfg.data.index_cache).iloc[:, 0]
    raw_index.name = cfg.data.index
    n_before = len(panel)
    panel, index = trim_to_common_calendar(panel, raw_index)
    return Market(
        name=cfg.name, panel=panel, index=index, report=report,
        panel_sha=sha256_file(cfg.data.cache), index_sha=sha256_file(cfg.data.index_cache),
        n_trimmed=n_before - len(panel),
    )
