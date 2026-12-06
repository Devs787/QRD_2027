"""Step 9: paper trading of the FROZEN A5 + Regime-ACI strategy (no orders, no broker).

Design rule: the daily pipeline REUSES the research code path rather than re-implementing
it, so the paper strategy is the backtested strategy by construction:

    pair selection   pairs.select_pairs on the 504 rows before the window starts
    forecasts        walkforward.build_window_frame + run_pair_conformal (regime_aci)
    regimes          regime.regime_labels_for_window (filtered, data <= t)
    decisions/costs  backtest.backtest_pair with cfg.execution (Step 5 explicit costs)
    P(profit)        reliability.build_signals features + a model fitted ONCE at freeze

For a day t the current window is cut off at t (``trade_end = t + 1``). The backtest is
then run on the window's forecasts up to t followed by placeholder rows (NaN z-score, zero
returns) out to the window's nominal end. Every decision at a row <= t uses only data up
to that row, so the placeholders change nothing at or before t; they exist only so the
backtest does not treat t as the window's last day and flatten.

Data structures: ``run_day`` is pure (DataFrames in, DataFrames out) so it can be tested
without touching disk; ``Ledger`` owns every file write and the hash chain.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from .config import Config
from .execution import borrow_rate_daily, short_notional, side_cost_rate
from .walkforward import Window

LOG = logging.getLogger("racspt.paper")
DAY_FILES = ("predictions", "fills", "trade_outcomes", "interval_outcomes")
SIDE_DIR = {"LONG_SPREAD": 1, "SHORT_SPREAD": -1}


# ----------------------------------------------------------------------------------
# hashing
# ----------------------------------------------------------------------------------


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_path(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def code_sha(src_dir: Path) -> str:
    """One hash over every library module (name + bytes, sorted): any edit changes it."""
    h = hashlib.sha256()
    for f in sorted(Path(src_dir).glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def load_paper_cfg(path: str | Path) -> dict:
    """The paper settings: a plain dict, hashed into the manifest as a file."""
    return yaml.safe_load(Path(path).read_text())


# ----------------------------------------------------------------------------------
# window geometry, anchored at the paper start date
# ----------------------------------------------------------------------------------


def paper_window(cal: pd.DatetimeIndex, start_date: pd.Timestamp, asof: pd.Timestamp,
                 cfg: Config) -> Window:
    """The window that contains ``asof``, truncated at ``asof``.

    Windows tile the calendar from the paper start: window k trades rows
    ``[anchor + k*T, anchor + (k+1)*T)`` and forms on the F rows before. ``trade_end`` is
    ``asof + 1``, so ``run_pair_conformal`` stops at ``asof`` and never reads past it.
    """
    from .features import MAX_LOOKBACK

    F, T, step = cfg.windows.formation_days, cfg.windows.trading_days, cfg.windows.step_days
    if step != T:
        raise ValueError("paper windows assume step_days == trading_days")
    anchor = int(cal.searchsorted(pd.Timestamp(start_date)))
    if anchor >= len(cal) or asof not in cal:
        raise ValueError(f"asof {asof.date()} not in calendar / before start")
    pos = int(cal.get_loc(asof))
    if pos < anchor:
        raise ValueError(f"asof {asof.date()} is before the paper start {cal[anchor].date()}")
    k = (pos - anchor) // T
    ts = anchor + k * T
    fs = ts - F
    if fs - MAX_LOOKBACK < 0:
        raise ValueError(f"need {F + MAX_LOOKBACK} rows before {cal[ts].date()}, have {ts}")
    return Window(idx=k, form_start=fs, form_end=ts, trade_start=ts, trade_end=pos + 1,
                  form_start_date=cal[fs], form_end_date=cal[ts - 1],
                  trade_start_date=cal[ts], trade_end_date=cal[pos], is_holdout=False)


# ----------------------------------------------------------------------------------
# data: snapshot preparation and validation
# ----------------------------------------------------------------------------------


def prepare_snapshot(panel_raw: pd.DataFrame, index_raw: pd.Series, tickers: List[str],
                     ffill_limit: int) -> Tuple[pd.DataFrame, pd.Series, List[dict]]:
    """Frozen universe, short-gap forward fill (never back-fill), shared calendar.

    Unlike ``data.clean_panel`` this NEVER drops a ticker: the paper universe is frozen,
    so a missing ticker is a validation failure, not a reason to change the universe.
    """
    from .data import _ffill_short_gaps, trim_to_common_calendar

    issues: List[dict] = []
    missing = [t for t in tickers if t not in panel_raw.columns]
    if missing:
        issues.append({"severity": "error", "check": "universe",
                       "detail": f"missing tickers {missing}"})
        return panel_raw, index_raw, issues
    p = panel_raw[tickers].dropna(how="all")
    p = _ffill_short_gaps(p, ffill_limit)
    p, idx = trim_to_common_calendar(p.dropna(how="any"), index_raw)
    return p, idx, issues


def validate_snapshot(panel: pd.DataFrame, index: pd.Series, asof: pd.Timestamp,
                      last_date: Optional[pd.Timestamp], need_rows: int,
                      prev_panel: Optional[pd.DataFrame], val: dict) -> List[dict]:
    """Every check returns a row; ``severity == "error"`` blocks the day."""
    out: List[dict] = []

    def add(ok: bool, check: str, detail: str, sev: str = "error") -> None:
        out.append({"severity": "ok" if ok else sev, "check": check, "detail": detail})

    add(asof.weekday() < 5, "asof is a weekday", str(asof.date()))
    add(len(panel) > 0 and panel.index[-1] == asof, "snapshot ends at asof",
        f"last row {panel.index[-1].date() if len(panel) else None}")
    add(last_date is None or asof > last_date, "asof after last ledger day",
        f"last ledger day {last_date.date() if last_date is not None else None}")
    add(panel.index.is_monotonic_increasing and not panel.index.duplicated().any(),
        "calendar sorted, no duplicate dates", "")
    add(len(panel) >= need_rows, "enough history", f"{len(panel)} rows, need {need_rows}")
    add(bool(np.isfinite(panel.to_numpy()).all() and (panel.to_numpy() > 0).all()),
        "prices finite and positive", "")
    add(bool(np.isfinite(index.to_numpy()).all()), "index finite", "")
    r = np.log(panel).diff().iloc[-need_rows:]
    big = r.abs() > val["max_abs_log_return"]
    add(not big.to_numpy().any(), "no extreme daily return",
        "; ".join(f"{c}@{d.date()}" for d, c in big.stack()[big.stack()].index[:10]))
    if prev_panel is not None:
        common = panel.index.intersection(prev_panel.index)
        a = np.log(panel.loc[common]).diff().iloc[1:]
        b = np.log(prev_panel.loc[common, panel.columns]).diff().iloc[1:]
        diff = (a - b).abs()
        frac = float((diff > val["revision_tol"]).to_numpy().mean()) if len(diff) else 0.0
        add(frac <= val["max_revision_frac"], "history matches previous snapshot",
            f"{frac:.4%} of past returns revised", sev="warning")
    return out


# ----------------------------------------------------------------------------------
# regimes with filtered probabilities (regime.py exposes only the argmax)
# ----------------------------------------------------------------------------------


def regime_probabilities(index: pd.Series, cfg: Config, w: Window,
                         cal: pd.DatetimeIndex) -> Tuple[pd.Series, pd.DataFrame]:
    """Labels exactly as regime_labels_for_window, plus p(state | data <= t) per name."""
    from .regime import (build_observations, diag_variances, fit_regime_model,
                         forward_filter)

    fitted = fit_regime_model(index, cfg, cal[w.form_start:w.form_end])
    obs, dates = build_observations(index, cfg.regime.vol_window)
    keep = dates <= cal[w.trade_end - 1]
    m = fitted.model
    post = forward_filter(fitted.standardise(obs[keep]), m.startprob_, m.transmat_,
                          m.means_, diag_variances(m))
    names = [fitted.names[i] for i in range(post.shape[1])]
    probs = pd.DataFrame(post, index=dates[keep], columns=[f"p_{n}" for n in names])
    labels = pd.Series([names[int(s)] for s in post.argmax(axis=1)], index=dates[keep],
                       name="regime")
    return labels, probs


# ----------------------------------------------------------------------------------
# the day
# ----------------------------------------------------------------------------------


@dataclass
class Frozen:
    """Everything fixed at freeze time that a day needs (no file I/O inside run_day)."""

    cfg: Config
    strategy: str
    mode: str
    profit_model: object          # calibrated classifier, or None
    return_model: object          # regressor, or None
    base_rate: float
    regime_prior: pd.DataFrame    # regime, n, n_covered (historical, matured before start)


def _pad(fc: pd.DataFrame, n_total: int) -> pd.DataFrame:
    """Append placeholder rows (NaN z, never a signal) out to the window's full length."""
    n_pad = n_total - len(fc)
    if n_pad <= 0:
        return fc
    fut = pd.bdate_range(fc.index[-1] + pd.Timedelta(days=1), periods=n_pad)
    pad = pd.DataFrame(np.nan, index=fut, columns=fc.columns)
    pad["regime"] = None
    return pd.concat([fc, pad])


def run_day(panel: pd.DataFrame, index: pd.Series, asof: pd.Timestamp,
            start_date: pd.Timestamp, pair_table: pd.DataFrame, fz: Frozen,
            past_intervals: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    """All records for one day. ``panel``/``index`` may extend past asof: they are cut."""
    from .backtest import backtest_pair
    from .data import log_returns
    from .pairs import selected_pairs
    from .reliability import FEATURES, PAIR_STATS, build_signals
    from .strategy import get, hedge_weights
    from .walkforward import build_window_frame, run_pair_conformal

    cfg, h = fz.cfg, fz.cfg.features.horizon
    if not cfg.execution.enabled:
        raise ValueError("paper trading requires the Step 5 explicit-cost model")
    panel, index = panel.loc[:asof], index.loc[:asof]
    cal = panel.index
    w = paper_window(cal, start_date, asof, cfg)
    pos = w.trade_end - 1
    labels, probs = regime_probabilities(index, cfg, w, cal)
    rets = log_returns(panel)
    spec = get(fz.strategy)
    sel = selected_pairs(pair_table)
    preds, fills, touts, iouts, evs, fcs = [], [], [], [], [], []
    for _, pr in sel.iterrows():
        a, b, beta = pr["stock_a"], pr["stock_b"], float(pr["beta"])
        name = f"{a}-{b}"
        frame = build_window_frame(panel, index, w, a, b, float(pr["alpha"]), beta, cfg,
                                   regime_labels=labels)
        fc = run_pair_conformal(frame, cfg, w, mode=fz.mode, use_regime=True,
                                label=f"{name}:{fz.mode}")
        res = backtest_pair(_pad(fc, cfg.windows.trading_days),
                            rets[a].reindex(cal), rets[b].reindex(cal), beta, spec, cfg,
                            name, w.idx)
        today = fc.iloc[-1]
        ev = res.events
        ev_today = ev[ev["date"] == asof] if len(ev) else ev
        tr = res.trades
        w_a, w_b = hedge_weights(beta)

        # ---- position at the close of asof (after today's fills) --------------------
        position, pending = "FLAT", ""
        if len(tr):
            open_ = tr[(tr["entry_date"] <= asof) & (tr["exit_date"] > asof)]
            if len(open_):
                position = str(open_["side"].iloc[0])
            if len(tr[(tr["decision_date"] <= asof) & (tr["entry_date"] > asof)]):
                pending = "ENTRY_PENDING"

        # ---- decision -----------------------------------------------------------------
        if len(ev_today):
            e = ev_today.iloc[0]
            status = str(e["status"])
            decision = ({"LONG_SPREAD": "BUY_SPREAD", "SHORT_SPREAD": "SELL_SPREAD"}[e["side"]]
                        if status == "accepted" else "NO_TRADE")
            sig_side, weight = str(e["side"]), float(e["weight"]) if status == "accepted" else 0.0
        else:
            stretched = np.isfinite(today["zscore"]) and abs(today["zscore"]) >= cfg.trade.z_entry
            status = ("last_day_of_window" if pos == w.trade_start + cfg.windows.trading_days - 1
                      and stretched else "no_signal")
            decision, sig_side, weight = "NO_TRADE", "", 0.0
        d = SIDE_DIR.get(sig_side, 0)
        rp = probs.loc[asof] if asof in probs.index else pd.Series(dtype=float)
        preds.append({
            "prediction_id": f"{asof.date()}|{name}", "date": asof, "window": w.idx,
            "pair": name, "stock_a": a, "stock_b": b, "beta": beta,
            "w_a": w_a, "w_b": w_b, "close_a": float(panel[a].iloc[-1]),
            "close_b": float(panel[b].iloc[-1]), "zscore": today["zscore"],
            "spread": today["spread"], "spread_volatility": today["spread_volatility"],
            "y_hat": today["y_hat"], "lower_90": today["lower"], "upper_90": today["upper"],
            "gate_lower": today["gate_lower"], "gate_upper": today["gate_upper"],
            "regime": today["regime"], **{c: float(rp[c]) for c in rp.index},
            "alpha_t": today["alpha_t"], "cal_n": today["cal_n"],
            "signal_side": sig_side, "status": status, "decision": decision,
            "weight": weight, "position_after_close": position, "pending": pending,
            "est_cost_round_trip": 2 * side_cost_rate(cfg),
            "est_borrow_max_hold": (borrow_rate_daily(cfg) * short_notional(d, w_a, w_b)
                                    * cfg.trade.max_hold if d else np.nan),
            "cost_buffer": float(ev_today["cost_buffer"].iloc[0]) if len(ev_today) else np.nan,
        })
        if len(ev_today):
            evs.append(ev_today)
            f = fc.loc[[asof]].reset_index()
            f["pair"], f["mode"] = name, fz.mode
            fcs.append(f)

        # ---- fills and closed trades known at this close ------------------------------
        if len(tr):
            for _, t in tr[tr["entry_date"] == asof].iterrows():
                fills.append({"trade_id": f"{t['entry_date'].date()}|{name}", "pair": name,
                              "decision_date": t["decision_date"], "fill_date": asof,
                              "side": t["side"], "weight": t["weight"],
                              "price_a": float(panel[a].loc[asof]),
                              "price_b": float(panel[b].loc[asof]),
                              "cost_entry": side_cost_rate(cfg) * t["weight"]})
            for _, t in tr[tr["exit_date"] == asof].iterrows():
                touts.append({"trade_id": f"{t['entry_date'].date()}|{name}", "pair": name,
                              "entry_date": t["entry_date"], "exit_date": asof,
                              "side": t["side"], "weight": t["weight"],
                              "entry_price_a": float(panel[a].loc[t["entry_date"]]),
                              "entry_price_b": float(panel[b].loc[t["entry_date"]]),
                              "exit_price_a": float(panel[a].loc[asof]),
                              "exit_price_b": float(panel[b].loc[asof]),
                              "holding_days": t["holding_days"],
                              "gross_return": t["net_return"] + t["cost_trading"] + t["cost_borrow"],
                              "cost_trading": t["cost_trading"], "cost_borrow": t["cost_borrow"],
                              "net_return": t["net_return"], "exit_reason": t["exit_reason"]})
        # ---- interval outcome: the forecast issued h rows ago matured today -----------
        o = pos - h
        if o >= w.trade_start:
            r = fc.iloc[o - w.trade_start]
            iouts.append({"prediction_id": f"{fc.index[o - w.trade_start].date()}|{name}",
                          "origin_date": fc.index[o - w.trade_start], "matured_date": asof,
                          "pair": name, "regime": r["regime"], "y_hat": r["y_hat"],
                          "lower_90": r["lower"], "upper_90": r["upper"],
                          "target": r["target"],
                          "covered": bool(r["covered"]) if pd.notna(r["covered"]) else None})

    pred = pd.DataFrame(preds)
    order = list(pred.columns)
    # ---- P(profit), E[net], past-only regime coverage for gate-ruled signals ---------
    for c in ("p_profit", "base_rate", "expected_net_return", "regime_past_coverage",
              "regime_past_n"):
        pred[c] = np.nan
    if evs and fz.profit_model is not None:
        ev = pd.concat(evs, ignore_index=True)
        fcd = pd.concat(fcs, ignore_index=True)
        pst = pair_table[pair_table["selected"].astype(bool)].assign(
            window=w.idx, pair=lambda t: t["stock_a"] + "-" + t["stock_b"])[
            ["window", "pair", *PAIR_STATS]]
        sig = build_signals(ev, fcd, pst, fz.strategy, fz.mode, h)
        if len(sig):
            p = fz.profit_model.predict_proba(sig[FEATURES])[:, 1]
            e = fz.return_model.predict(sig[FEATURES])
            m = pred.set_index("pair")
            m.loc[sig["pair"], "p_profit"] = p
            m.loc[sig["pair"], "expected_net_return"] = e
            m.loc[sig["pair"], "base_rate"] = fz.base_rate
            pred = m.reset_index()[order + ["p_profit", "base_rate", "expected_net_return",
                                            "regime_past_coverage", "regime_past_n"]]
    cov = past_regime_coverage(fz.regime_prior, past_intervals, asof)
    pred["regime_past_n"] = pred["regime"].map(lambda r: cov.get(r, (np.nan, 0))[1])
    pred["regime_past_coverage"] = pred["regime"].map(lambda r: cov.get(r, (np.nan, 0))[0])
    return {"predictions": pred, "fills": pd.DataFrame(fills),
            "trade_outcomes": pd.DataFrame(touts), "interval_outcomes": pd.DataFrame(iouts),
            "window": w}


def past_regime_coverage(prior: pd.DataFrame, past: Optional[pd.DataFrame],
                         asof: pd.Timestamp) -> Dict[str, Tuple[float, int]]:
    """Historical prior + paper intervals that matured STRICTLY before asof."""
    n = prior.set_index("regime")["n"].astype(float).to_dict()
    k = prior.set_index("regime")["n_covered"].astype(float).to_dict()
    if past is not None and len(past):
        p = past[pd.to_datetime(past["matured_date"]) < asof]
        for reg, g in p.groupby("regime"):
            n[reg] = n.get(reg, 0.0) + len(g)
            k[reg] = k.get(reg, 0.0) + g["covered"].astype(bool).sum()
    return {r: (k[r] / n[r] if n[r] else np.nan, int(n[r])) for r in n}


# ----------------------------------------------------------------------------------
# freeze-time fits
# ----------------------------------------------------------------------------------


def fit_profit_models(sig: pd.DataFrame, cutoff: pd.Timestamp, pc: dict, seed: int):
    """One fit at freeze, with the SAME nested selection as reliability.walk_forward_profit.

    Training rows: signals dated before ``cutoff - embargo`` (their trades had closed).
    Returns (classifier, regressor, base_rate, chosen_name, n_train).
    """
    from sklearn.base import clone
    from sklearn.ensemble import HistGradientBoostingRegressor

    from .reliability import FEATURES, _brier, _candidates

    emb = pd.offsets.BDay(pc["embargo_bdays"])
    train = sig[sig["date"] < cutoff - emb]
    cands = _candidates(pc["models"], seed, pc["cv_splits"])
    v0 = train["date"].iloc[int(len(train) * (1 - pc["val_frac"]))]
    inner, val = train[train["date"] < v0 - emb], train[train["date"] >= v0]
    scores = {n: _brier(clone(e).fit(inner[FEATURES], inner["win"]).predict_proba(
        val[FEATURES])[:, 1], val["win"].to_numpy(float)) for n, e in cands.items()}
    chosen = min(scores, key=scores.get)
    clf = clone(cands[chosen]).fit(train[FEATURES], train["win"])
    reg = HistGradientBoostingRegressor(random_state=seed, **pc["regressor"]).fit(
        train[FEATURES], train["counterfactual_net_return"])
    return clf, reg, float(train["win"].mean()), chosen, len(train)


def regime_prior(forecasts: pd.DataFrame, mode: str) -> pd.DataFrame:
    f = forecasts[(forecasts["mode"] == mode) & forecasts["target"].notna()]
    g = f.groupby("regime")["covered"].agg(n="size", n_covered=lambda s: s.astype(bool).sum())
    return g.reset_index()


# ----------------------------------------------------------------------------------
# the ledger: write-once day folders + hash chain
# ----------------------------------------------------------------------------------


class LedgerError(RuntimeError):
    pass


class Ledger:
    """``<root>/days/<YYYY-MM-DD>/{predictions,fills,trade_outcomes,interval_outcomes}.csv``.

    A day folder is written once and made read-only. ``chain.csv`` links each day to the
    previous one: ``link = sha256(prev_link | date | file hashes)``, so editing or
    deleting any past file is detectable by :meth:`verify`.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.days = self.root / "days"
        self.chain_path = self.root / "chain.csv"

    def chain(self) -> pd.DataFrame:
        if not self.chain_path.exists():
            return pd.DataFrame(columns=["date", "files", "prev_link", "link"])
        return pd.read_csv(self.chain_path, dtype=str)

    def last_date(self) -> Optional[pd.Timestamp]:
        c = self.chain()
        return pd.Timestamp(c["date"].iloc[-1]) if len(c) else None

    def read_all(self, name: str) -> pd.DataFrame:
        parts = [pd.read_csv(f) for f in sorted(self.days.glob(f"*/{name}.csv"))
                 if f.stat().st_size > 1]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def check_duplicates(self, tables: Dict[str, pd.DataFrame]) -> None:
        p = tables["predictions"]
        if p.duplicated(["date", "pair"]).any():
            raise LedgerError("duplicate (date, pair) in today's predictions")
        for name, key in (("fills", "trade_id"), ("trade_outcomes", "trade_id"),
                          ("interval_outcomes", "prediction_id")):
            t = tables[name]
            if not len(t):
                continue
            if t[key].duplicated().any():
                raise LedgerError(f"duplicate {key} in today's {name}")
            old = self.read_all(name)
            if len(old) and t[key].isin(old[key]).any():
                raise LedgerError(f"{name}: {key} already recorded on an earlier day")

    def write_day(self, asof: pd.Timestamp, tables: Dict[str, pd.DataFrame],
                  log_text: str) -> str:
        day = self.days / str(asof.date())
        last = self.last_date()
        if last is not None and asof <= last:
            raise LedgerError(f"{asof.date()} is not after the last ledger day {last.date()}")
        if day.exists():
            raise LedgerError(f"{day} already exists; the ledger is write-once")
        self.check_duplicates(tables)
        day.mkdir(parents=True)
        shas = []
        for name in DAY_FILES:
            f = day / f"{name}.csv"
            tables[name].to_csv(f, index=False)
            shas.append(f"{name}:{sha256_path(f)}")
        (day / "run_log.txt").write_text(log_text)
        shas.append(f"run_log:{sha256_path(day / 'run_log.txt')}")
        for f in day.iterdir():
            os.chmod(f, 0o444)
        c = self.chain()
        prev = c["link"].iloc[-1] if len(c) else "GENESIS"
        files = ";".join(shas)
        link = sha256_bytes(f"{prev}|{asof.date()}|{files}".encode())
        row = pd.DataFrame([{"date": str(asof.date()), "files": files, "prev_link": prev,
                             "link": link}])
        row.to_csv(self.chain_path, mode="a", header=not self.chain_path.exists(),
                   index=False)
        return link

    def verify(self) -> List[str]:
        """Empty list = intact. Otherwise one message per problem."""
        problems: List[str] = []
        prev = "GENESIS"
        c = self.chain()
        for _, r in c.iterrows():
            if r["prev_link"] != prev:
                problems.append(f"{r['date']}: chain broken (prev_link mismatch)")
            day = self.days / r["date"]
            for item in r["files"].split(";"):
                name, sha = item.split(":")
                f = day / (f"{name}.txt" if name == "run_log" else f"{name}.csv")
                if not f.exists():
                    problems.append(f"{r['date']}: {f.name} missing")
                elif sha256_path(f) != sha:
                    problems.append(f"{r['date']}: {f.name} was modified")
            if sha256_bytes(f"{prev}|{r['date']}|{r['files']}".encode()) != r["link"]:
                problems.append(f"{r['date']}: link hash mismatch")
            prev = r["link"]
        on_disk = {p.name for p in self.days.glob("*")} if self.days.exists() else set()
        extra = on_disk - set(c["date"])
        if extra:
            problems.append(f"day folders not in the chain: {sorted(extra)}")
        return problems


def write_manifest(path: Path, manifest: dict) -> None:
    if path.exists():
        raise LedgerError(f"{path} exists: v1 is already frozen (make v2 instead)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    os.chmod(path, 0o444)


def check_manifest(manifest: dict, paper_cfg_path: Path, src_dir: Path) -> List[str]:
    """Refuse to run if the code or either config differs from what was frozen."""
    bad = []
    pc = load_paper_cfg(paper_cfg_path)
    if sha256_path(paper_cfg_path) != manifest["paper_config_sha"]:
        bad.append("paper config changed since freeze")
    if sha256_path(Path(pc["strategy_config"])) != manifest["strategy_config_sha"]:
        bad.append("strategy config changed since freeze")
    if code_sha(src_dir) != manifest["code_sha"]:
        bad.append("library code (src/racspt) changed since freeze")
    root = Path(pc["ledger_dir"])
    for f, key in (("profit_models.joblib", "profit_models_sha"),
                   ("regime_prior.csv", "regime_prior_sha")):
        if key in manifest and (not (root / f).exists()
                                or sha256_path(root / f) != manifest[key]):
            bad.append(f"frozen artefact {f} missing or changed since freeze")
    return bad


# ----------------------------------------------------------------------------------
# freeze-time artefacts, shared by the freeze script and the replay check
# ----------------------------------------------------------------------------------


def history_artifacts(pc: dict, cfg: Config, cutoff: pd.Timestamp) -> dict:
    """Fit P(profit) / E[net] on historical signals before ``cutoff`` and build the
    regime-coverage prior from historical intervals that matured before ``cutoff``."""
    from .reliability import build_signals, pair_stats

    run = Path(pc["history_run"])
    ev = pd.read_csv(run / "events.csv")
    fc = pd.read_csv(run / "forecasts.csv",
                     usecols=["date", "pair", "window", "mode", "alpha_t", "q", "q_gate",
                              "target", "covered", "regime", "spread_volatility"])
    sig = build_signals(ev, fc, pair_stats(Path(pc["history_pairs"])), pc["strategy"],
                        pc["mode"], cfg.features.horizon)
    clf, reg, base, chosen, n = fit_profit_models(sig, cutoff, pc["profit"], cfg.seed)
    f = fc[fc["mode"] == pc["mode"]].copy()
    f["date"] = pd.to_datetime(f["date"])
    cal = pd.DatetimeIndex(sorted(f["date"].unique()))
    mat = cal.searchsorted(f["date"]) + cfg.features.horizon
    f = f[(mat < len(cal))]
    f = f[cal[mat[mat < len(cal)]] < cutoff]
    return {"profit_model": clf, "return_model": reg, "base_rate": base,
            "chosen_model": chosen, "n_train": n, "regime_prior": regime_prior(f, pc["mode"])}


def load_frozen(pc: dict, root: Path) -> Frozen:
    import joblib

    from .config import load_config

    cfg = load_config(pc["strategy_config"])
    models = joblib.load(root / "profit_models.joblib")
    return Frozen(cfg=cfg, strategy=pc["strategy"], mode=pc["mode"],
                  profit_model=models["profit_model"], return_model=models["return_model"],
                  base_rate=models["base_rate"],
                  regime_prior=pd.read_csv(root / "regime_prior.csv"))
