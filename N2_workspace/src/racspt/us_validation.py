"""US long-history validation (exploratory; research/30y-historical-data).

Three checks, each a pure function so it is testable offline:

1. Survivorship  - which S&P 500 members of the sample period does Yahoo still serve?
                   A universe of *today's* large caps run back to 1996 silently drops every
                   company that failed or was acquired; this measures how big that hole is
                   and whether a point-in-time universe is even buildable from Yahoo.
2. Overlap       - does the new 30-year download agree, day by day, with the frozen
                   2014-2026 cache? Prices may differ by a constant dividend-adjustment
                   factor, so *returns* are compared, not prices.
3. Jumps         - is each one-day move above the threshold a real market event, or a
                   bad split adjustment? A jump within a few days of a recorded split is
                   suspect; one with no split nearby (and often a big index move the same
                   day) is treated as genuine.

None of these is an *independent-source* price check: Stooq blocks scripted downloads
and every other free source needs a new dependency or an API key (CLAUDE.md rule 6).
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd


def to_yahoo(sym: str) -> str:
    """S&P lists use 'BRK.B'; Yahoo uses 'BRK-B'."""
    return sym.replace(".", "-")


# ----------------------------------------------------------------------------------
# 1. Survivorship
# ----------------------------------------------------------------------------------


def load_membership(path) -> pd.DataFrame:
    """ticker,start_date,end_date -> DataFrame with Yahoo symbols and parsed dates.

    A DataFrame, not a dict ticker->(start,end): one ticker can have SEVERAL membership
    spells (e.g. AAL 1996-1997 and 2015-2024), so the natural key is the spell, not the
    ticker. An empty end_date means "still a member" and is kept as NaT.
    """
    df = pd.read_csv(path, dtype=str)
    df["ticker"] = df["ticker"].map(to_yahoo)
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])
    return df


def universe_membership(m: pd.DataFrame, universe: Iterable[str],
                        sample_start: pd.Timestamp) -> pd.DataFrame:
    """For each ticker in OUR universe: first S&P entry, member at sample start?"""
    rows = []
    for t in universe:
        spells = m[m["ticker"] == t]
        if spells.empty:
            rows.append({"ticker": t, "first_sp500_date": pd.NaT,
                         "member_at_start": False, "in_membership_file": False})
            continue
        at_start = ((spells["start_date"] <= sample_start) &
                    (spells["end_date"].isna() | (spells["end_date"] >= sample_start))).any()
        rows.append({"ticker": t, "first_sp500_date": spells["start_date"].min(),
                     "member_at_start": bool(at_start), "in_membership_file": True})
    return pd.DataFrame(rows).set_index("ticker")


def departed_members(m: pd.DataFrame, sample_start: pd.Timestamp) -> pd.DataFrame:
    """Spells that ENDED inside the sample and whose ticker is not a member today.

    These are the companies a today's-constituents universe cannot see.
    """
    current = set(m.loc[m["end_date"].isna(), "ticker"])
    d = m[(m["end_date"] >= sample_start) & ~m["ticker"].isin(current)].copy()
    d["start_date"] = d["start_date"].clip(lower=sample_start)
    return d.sort_values("end_date").reset_index(drop=True)


def classify_coverage(departed: pd.DataFrame, panel: pd.DataFrame,
                      min_frac: float) -> pd.DataFrame:
    """For each departed spell, does Yahoo hold prices for the membership period?

    verdict:
      no_data   - Yahoo returned nothing for the symbol.
      recycled  - Yahoo's data starts after the spell ended: the symbol now belongs to a
                  DIFFERENT company, so its prices must not be used for this spell.
      partial   - some, but < min_frac, of the spell's business days have prices.
      covered   - >= min_frac of the spell's business days have prices.
    """
    out = departed.copy()
    verdicts, fracs = [], []
    for _, r in departed.iterrows():
        t = r["ticker"]
        s = panel[t].dropna() if t in panel.columns else pd.Series(dtype=float)
        if s.empty:
            verdicts.append("no_data"); fracs.append(0.0); continue
        if s.index.min() > r["end_date"]:
            verdicts.append("recycled"); fracs.append(0.0); continue
        days = pd.bdate_range(r["start_date"], r["end_date"])
        frac = float(s.index.isin(days).sum() / max(len(days), 1))
        fracs.append(frac)
        verdicts.append("covered" if frac >= min_frac else "partial")
    out["yahoo_frac"] = fracs
    out["verdict"] = verdicts
    return out


# ----------------------------------------------------------------------------------
# 2. Overlap with the frozen cache
# ----------------------------------------------------------------------------------


def overlap_consistency(new: pd.DataFrame, frozen: pd.DataFrame,
                        tol_logret: float) -> pd.DataFrame:
    """Per ticker: on dates both panels have, how often do daily log returns disagree?"""
    common = [c for c in frozen.columns if c in new.columns]
    dates = new.index.intersection(frozen.index)
    rn = np.log(new.loc[dates, common]).diff()
    rf = np.log(frozen.loc[dates, common]).diff()
    diff = (rn - rf).abs()
    both = rn.notna() & rf.notna()
    return pd.DataFrame({
        "n_days": both.sum(),
        "n_mismatch": (diff > tol_logret).sum(),
        "max_abs_diff": diff.max(),
    }).rename_axis("ticker")


# ----------------------------------------------------------------------------------
# 3. Jumps vs splits
# ----------------------------------------------------------------------------------


def classify_jumps(panel: pd.DataFrame, index: pd.Series,
                   splits: Dict[str, pd.Series], jump_abs_logret: float,
                   split_window_days: int) -> pd.DataFrame:
    """Every |log return| > threshold, with the index move and nearby splits.

    ``splits`` maps ticker -> Series(date -> ratio); a dict because it is a lookup by
    ticker and only the jumpy tickers are ever fetched.
    """
    idx_lr = np.log(index).diff()
    rows = []
    for t in panel.columns:
        lr = np.log(panel[t].dropna()).diff().dropna()
        sp = splits.get(t, pd.Series(dtype=float)).copy()
        sp.index = pd.DatetimeIndex(sp.index)
        if sp.index.tz is not None:  # yfinance splits are exchange-local tz-aware
            sp.index = sp.index.tz_localize(None)
        for d, v in lr[lr.abs() > jump_abs_logret].items():
            near = sp[(sp.index >= d - pd.Timedelta(days=split_window_days)) &
                      (sp.index <= d + pd.Timedelta(days=split_window_days))]
            rows.append({
                "ticker": t, "date": d, "logret": float(v),
                "index_logret": float(idx_lr.get(d, np.nan)),
                "split_nearby": len(near) > 0,
                "split_ratio": float(near.iloc[0]) if len(near) else np.nan,
                "verdict": "suspect_adjustment" if len(near) else "likely_genuine",
            })
    cols = ["ticker", "date", "logret", "index_logret", "split_nearby",
            "split_ratio", "verdict"]
    return pd.DataFrame(rows, columns=cols)


def exclusions(quality: pd.DataFrame, jumps: pd.DataFrame,
               overlap: pd.DataFrame, max_missing_frac: float,
               max_flat_runs: int) -> Dict[str, str]:
    """ticker -> documented reason. Empty dict = nothing excluded.

    Note: late listing is NOT a reason here; whether a ticker has enough history is the
    walk-forward cleaner's job (clean_panel), so it is decided per run, not baked in.
    """
    why: Dict[str, str] = {}
    for t, r in quality.iterrows():
        if r["nonpositive_prices"] > 0:
            why[t] = f"{int(r['nonpositive_prices'])} non-positive prices"
        elif r["missing_after_listing"] > max_missing_frac:
            why[t] = f"missing {r['missing_after_listing']:.1%} of days after listing"
        elif r["n_flat_runs"] > max_flat_runs:
            why[t] = f"{int(r['n_flat_runs'])} stale-price runs"
    for t, g in jumps[jumps["verdict"] == "suspect_adjustment"].groupby("ticker"):
        why.setdefault(t, f"{len(g)} jump(s) next to a split: adjustment suspect")
    for t, r in overlap.iterrows():
        if r["n_mismatch"] > 0:
            why.setdefault(t, f"{int(r['n_mismatch'])} return mismatches vs frozen cache")
    return why
