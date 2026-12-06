"""Walk-forward window geometry (spec 5.1).

Only the *geometry* lives here for now; the full walk-forward driver is milestone M5.
It is defined this early because M2 selects pairs **per window**, and both milestones
must agree on exactly which rows are "formation" and which are "trading" — duplicating
that arithmetic in two places is how off-by-one look-ahead gets in.

Geometry: formation F = 504 trading days, trading T = 126, step = 126. Windows are cut
by **integer row position**, never by calendar date, because the number of trading days
in a calendar year differs between the NSE and the NYSE and between years. Positional
slicing makes "504 trading days" mean the same thing everywhere.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import pandas as pd

from .config import Config

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Window:
    """One walk-forward window: a formation block followed by a trading block.

    Frozen, and it stores *positions* (``form_start`` .. ``trade_end``) plus the matching
    dates. Positions are what the code slices with; the dates exist so that logs, result
    files and the paper's tables are human-readable. Carrying both, computed once, avoids
    a second place where a date could be converted to a position differently.

    Half-open convention throughout, matching Python slicing: rows
    ``[form_start, form_end)`` are formation, ``[trade_start, trade_end)`` are trading,
    and ``form_end == trade_start``.
    """

    idx: int                    # 0-based window number
    form_start: int
    form_end: int               # == trade_start
    trade_start: int
    trade_end: int
    form_start_date: pd.Timestamp
    form_end_date: pd.Timestamp
    trade_start_date: pd.Timestamp
    trade_end_date: pd.Timestamp
    is_holdout: bool

    @property
    def n_formation(self) -> int:
        return self.form_end - self.form_start

    @property
    def n_trading(self) -> int:
        return self.trade_end - self.trade_start

    def label(self) -> str:
        return (f"W{self.idx:02d} trade {self.trade_start_date.date()}"
                f"..{self.trade_end_date.date()}" + (" [HOLDOUT]" if self.is_holdout else ""))


def make_windows(
    dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    cfg: Config,
    apply_holdout: bool | None = None,
    warmup: int | None = None,
) -> List[Window]:
    """Cut a date index into walk-forward windows.

    ``warmup`` reserves that many rows at the START of the sample so that every
    formation window has enough earlier history for the rolling features to be warm on
    its first row. It defaults to ``features.MAX_LOOKBACK`` (81). Without it the first
    window begins at row 0, has no history to warm up from, and silently trains on ~425
    rows instead of 504 -- a 16% smaller training set than every other window, which
    makes its per-window metrics not comparable with the rest. Reserving the rows costs
    one window per market and buys windows that are identical by construction.

    ``apply_holdout=None`` means "use ``cfg.holdout``". When holdout is in force the last
    ``cfg.windows.holdout_windows`` windows are **removed from the returned list**, not
    merely flagged: a window that is not returned cannot be looked at by accident, which
    is a stronger guarantee than a flag that some loop forgets to check (spec 5.1).

    Returns a ``list`` of frozen ``Window`` objects — ordered (time matters), and
    materialised rather than a generator because the walk-forward driver needs to know
    the count up front to report progress and to size result arrays.
    """
    dates = pd.DatetimeIndex(dates)
    F = cfg.windows.formation_days
    T = cfg.windows.trading_days
    step = cfg.windows.step_days
    n = len(dates)

    if warmup is None:
        from .features import MAX_LOOKBACK
        warmup = MAX_LOOKBACK

    if n < warmup + F + T:
        raise ValueError(
            f"need at least warmup+F+T={warmup + F + T} rows, have {n}"
        )

    raw: List[Tuple[int, int, int]] = []
    start = warmup
    while start + F + T <= n:
        raw.append((start, start + F, start + F + T))
        start += step
    # Any tail shorter than a full trading window is dropped rather than traded short:
    # a 40-day final window would have a different noise level from a 126-day one and
    # would distort the per-window Sharpe distribution.

    n_holdout = cfg.windows.holdout_windows
    hide = cfg.holdout if apply_holdout is None else apply_holdout

    windows: List[Window] = []
    for i, (fs, fe, te) in enumerate(raw):
        is_holdout = i >= len(raw) - n_holdout if n_holdout > 0 else False
        if hide and is_holdout:
            continue
        windows.append(
            Window(
                idx=i,
                form_start=fs, form_end=fe, trade_start=fe, trade_end=te,
                form_start_date=dates[fs],
                form_end_date=dates[fe - 1],
                trade_start_date=dates[fe],
                trade_end_date=dates[te - 1],
                is_holdout=is_holdout,
            )
        )
    return windows


def formation_slice(df: pd.DataFrame, w: Window) -> pd.DataFrame:
    """Rows of ``df`` in window ``w``'s formation block. The only data M2 and M3 may see."""
    return df.iloc[w.form_start : w.form_end]


def trading_slice(df: pd.DataFrame, w: Window) -> pd.DataFrame:
    """Rows of ``df`` in window ``w``'s trading block."""
    return df.iloc[w.trade_start : w.trade_end]


# ----------------------------------------------------------------------------------
# Per-pair rolling forecast + conformal pass (the other half of the prototype's
# walk_forward_conformal; the portfolio-level driver is milestone M5)
# ----------------------------------------------------------------------------------


def pair_window_positions(frame, window: Window):
    """Locate a window's formation and trading blocks inside a per-pair feature frame.

    This exists because of a bug it now makes impossible. A pair frame deliberately
    starts ``MAX_LOOKBACK`` rows *before* the formation window so the rolling features
    are warm on the window's first row. An earlier version of this module took a bare
    ``n_formation_rows`` count and sliced ``frame.iloc[:n_formation_rows]`` -- which
    starts at the warm-up rows, so the whole split slid backwards and the "trading" loop
    began inside the **formation** window. It was 2 days on the synthetic data and would
    scale to the full 81-row warm-up where more history exists. No look-ahead (the rows
    are all past data), but the model trained on the wrong window and the backtest traded
    days it had trained on.

    Resolving by **date** instead of by count removes the whole class of error: the frame
    tells us where the dates are, so a caller cannot misreport them.

    Returns ``(form_lo, form_hi, trade_lo, trade_hi)`` as half-open integer positions.
    Raises if the frame does not actually cover the window.
    """
    import numpy as np

    idx = frame.index
    form_mask = (idx >= window.form_start_date) & (idx <= window.form_end_date)
    trade_mask = (idx >= window.trade_start_date) & (idx <= window.trade_end_date)
    form_pos = np.flatnonzero(form_mask)
    trade_pos = np.flatnonzero(trade_mask)

    if form_pos.size == 0:
        raise ValueError(f"{window.label()}: frame has no formation rows")
    if trade_pos.size == 0:
        raise ValueError(f"{window.label()}: frame has no trading rows")

    form_lo, form_hi = int(form_pos[0]), int(form_pos[-1]) + 1
    trade_lo, trade_hi = int(trade_pos[0]), int(trade_pos[-1]) + 1

    # The blocks must be contiguous and adjacent: a gap would mean the frame dropped
    # rows in the middle of a window, which breaks the rolling-feature semantics.
    if form_hi != trade_lo:
        raise ValueError(
            f"{window.label()}: formation rows end at position {form_hi} but trading rows "
            f"start at {trade_lo}; the frame is missing rows between "
            f"{window.form_end_date.date()} and {window.trade_start_date.date()}"
        )
    if form_pos.size != form_hi - form_lo or trade_pos.size != trade_hi - trade_lo:
        raise ValueError(f"{window.label()}: window rows are not contiguous in the frame")

    # A hole punched in the middle of a block leaves the positions contiguous but the
    # COUNT short, so the contiguity check above cannot see it. Compare against the
    # window's own length instead.
    #
    # Trading rows are a hard error: the backtest marks a position every trading day and
    # divides by K, so a missing day would silently shorten the window and inflate
    # per-day returns. Formation rows only degrade the model, so they are a warning --
    # a pair whose stock listed late still deserves to be traded on what it has, and
    # make_train_split raises on its own if too few rows survive.
    if trade_hi - trade_lo != window.n_trading:
        raise ValueError(
            f"{window.label()}: frame has {trade_hi - trade_lo} trading rows, expected "
            f"{window.n_trading}; the pair is missing days inside the trading window"
        )
    if form_hi - form_lo != window.n_formation:
        LOG.warning("%s: frame has %d formation rows, expected %d (short history)",
                    window.label(), form_hi - form_lo, window.n_formation)
    return form_lo, form_hi, trade_lo, trade_hi


def run_pair_conformal(
    frame: "pd.DataFrame",
    cfg: "Config",
    window: Window,
    mode: str = "aci",
    use_regime: bool = False,
    label: str = "",
):
    """Walk one pair through one window: fit on F, then forecast each trading day.

    Returns a DataFrame indexed by trading date with the columns the strategy layer
    needs: ``y_hat``, ``lower``, ``upper``, ``q``, ``alpha_t``, ``target``, ``covered``,
    ``cal_n``, ``fell_back``, ``regime``.

    The loop is the heart of the no-look-ahead discipline, and it runs in this order for
    each trading row ``t``:

    1. **Release matured forecasts.** Any forecast issued at ``t - h`` or earlier now has
       a known target, so its residual enters the calibration set and (for ACI) updates
       alpha. This happens *before* step 2, because a residual that matured at today's
       close is legitimately available when today's interval is formed.
    2. **Issue today's interval** from the calibration state as it now stands.
    3. **Queue today's forecast** as pending. It cannot be scored for another ``h`` days.

    Note what is *not* here: no refit, and no peeking at ``frame["target"]`` except
    through step 1, where the row's maturity has already been checked.

    ``frame`` must span the window's formation and trading rows, and may (should) carry
    ``MAX_LOOKBACK`` extra rows of earlier history for feature warm-up. The boundary is
    resolved from ``window``'s dates by :func:`pair_window_positions`, never from a
    row count.
    """
    import numpy as np
    import pandas as pd

    from .conformal import ConformalState, MaturityQueue, PendingForecast, covered
    from .features import feature_matrix
    from .forecast import fit_pair_model

    h = cfg.features.horizon
    form_lo, form_hi, trade_lo, trade_hi = pair_window_positions(frame, window)

    formation = frame.iloc[form_lo:form_hi]
    fitted = fit_pair_model(formation, cfg, use_regime=use_regime, label=label)

    score = getattr(cfg.conformal, "score", "abs")
    if score not in ("abs", "vol_norm"):
        raise ValueError(f"conformal.score must be 'abs' or 'vol_norm', got {score!r}")
    sig_all = frame["spread_volatility"].to_numpy(dtype="float64")

    def scale_at(pos: int) -> float:
        # 1.0 for "abs" makes every expression below reduce exactly to the frozen code.
        if score == "abs":
            return 1.0
        s = sig_all[pos]
        return float(s) if np.isfinite(s) and s > 0 else float("nan")

    state = ConformalState.from_config(cfg, mode=mode)
    cal_res = fitted.cal_residuals
    if score == "vol_norm":
        # sigma at each calibration row's own origin: trailing data only.
        cal_sig = frame["spread_volatility"].reindex(fitted.cal_dates).to_numpy("float64")
        cal_res = np.where((cal_sig > 0) & np.isfinite(cal_sig),
                           cal_res / cal_sig, np.nan)
    state.seed(
        cal_res,
        regimes=fitted.cal_regimes if mode == "regime_aci" else None,
    )

    X_all, _ = feature_matrix(frame, use_regime=use_regime)
    y_all = frame["target"].to_numpy(dtype="float64")
    regime_all = (
        frame["regime_label"].to_numpy() if "regime_label" in frame.columns
        else np.full(len(frame), None, dtype=object)
    )
    y_hat_all = fitted.predict(X_all)

    queue = MaturityQueue()
    rows = []
    for pos in range(trade_lo, trade_hi):
        # 1. release what matured at this close
        for pf in queue.pop_matured(pos):
            y_true = y_all[pf.origin_pos]
            s0 = scale_at(pf.origin_pos)
            if np.isfinite(y_true) and np.isfinite(s0):
                # Residual normalised by the ORIGIN's sigma (s0 = 1 for "abs"); the
                # coverage flag still uses the interval exactly as it was issued.
                state.observe(
                    y_true=float(y_true) / s0, y_hat=pf.y_hat / s0,
                    covered=covered(float(y_true), pf.lower, pf.upper),
                    regime=pf.regime,
                )
        # 2. issue today's interval
        regime = regime_all[pos]
        reg = (None if regime is None or (isinstance(regime, float) and np.isnan(regime))
               else str(regime))
        y_hat = float(y_hat_all[pos])
        s_t = scale_at(pos)
        if np.isfinite(s_t):
            lo_n, hi_n, q_n, group, fb = state.predict_interval(y_hat / s_t, regime=reg)
            q = q_n * s_t
            lo, hi = (lo_n * s_t, hi_n * s_t) if score == "vol_norm" else (lo_n, hi_n)
        else:  # no usable sigma: abstain (infinite interval), never guess a scale
            q, group, fb = float("inf"), "__no_sigma__", False
            lo, hi = float("-inf"), float("inf")
        # The gate reads the SAME residuals at the decision level alpha_gate. Both are
        # recorded: `lower`/`upper` drive RQ1 coverage, `gate_lower`/`gate_upper` drive
        # the trading decision (spec 5.7, with the two levels separated -- see
        # config.ConformalCfg).
        q_gate = (state.gate_quantile(regime=reg) * s_t if np.isfinite(s_t)
                  else float("inf"))
        rows.append({
            "date": frame.index[pos], "y_hat": y_hat, "lower": lo, "upper": hi, "q": q,
            "gate_lower": y_hat - q_gate, "gate_upper": y_hat + q_gate, "q_gate": q_gate,
            "alpha_t": state.alpha_now(reg), "cal_n": state.n_residuals(reg),
            "cal_group": group, "fell_back": fb, "regime": reg,
            "target": y_all[pos],
            "covered": covered(float(y_all[pos]), lo, hi) if np.isfinite(y_all[pos]) else np.nan,
            "spread": float(frame["spread"].iloc[pos]),
            "zscore": float(frame["zscore"].iloc[pos]),
            "spread_volatility": float(frame["spread_volatility"].iloc[pos]),
        })
        # 3. today's forecast becomes pending
        queue.push(PendingForecast(origin_pos=pos, mature_pos=pos + h, y_hat=y_hat,
                                   lower=lo, upper=hi, regime=reg))

    out = pd.DataFrame(rows).set_index("date")

    # Guards: the bug this refactor fixes would have tripped both of these.
    assert out.index[0] == window.trade_start_date, (
        f"first traded day {out.index[0].date()} != window start "
        f"{window.trade_start_date.date()}"
    )
    assert out.index[-1] == window.trade_end_date, (
        f"last traded day {out.index[-1].date()} != window end "
        f"{window.trade_end_date.date()}"
    )
    assert fitted.cal_dates[-1] < window.trade_start_date, (
        "a calibration residual matured at or after the first trading day"
    )

    out.attrs["train_r2"] = fitted.train_r2
    out.attrs["cal_mae"] = fitted.cal_mae
    out.attrs["n_fallbacks"] = state.n_fallbacks
    out.attrs["n_formation_rows"] = form_hi - form_lo
    return out


def build_window_frame(
    panel: "pd.DataFrame",
    index_series,
    window: Window,
    stock_a: str,
    stock_b: str,
    alpha: float,
    beta: float,
    cfg: "Config",
    regime_labels=None,
):
    """Build the feature frame for one pair over one window, with warm-up history.

    One place that does this, so every caller (tests, scripts, the M5 driver) gets the
    same slice. The warm-up reaches ``MAX_LOOKBACK`` rows before the formation window;
    those rows are strictly past data relative to the window, so they leak nothing, and
    they stop the window's first rows being eaten by rolling-window warm-up.
    """
    from .features import MAX_LOOKBACK, build_pair_frame

    lo = max(0, window.form_start - MAX_LOOKBACK)
    sl = panel.iloc[lo : window.trade_end]
    return build_pair_frame(sl, stock_a, stock_b, alpha, beta, cfg,
                            index_series=index_series, regime_labels=regime_labels)


# ----------------------------------------------------------------------------------
# M5: the portfolio-level walk-forward driver
# ----------------------------------------------------------------------------------


def missing_pair_tables(windows, pair_tables: dict) -> list:
    """Indices of visible windows that have no pair table at all.

    A window whose table exists but selects zero pairs is a legitimate result (it is
    recorded with ``n_pairs = 0``). A window with NO table means pairs_report.py never
    ran for it (e.g. it was run with ``--max-windows`` or interrupted); running the
    walk-forward anyway would silently drop that period from every metric, so the caller
    must refuse instead. Returned as a sorted ``list`` so it prints cleanly in an error.
    """
    return sorted(w.idx for w in windows if pair_tables.get(w.idx) is None)


def load_pair_tables(cfg: "Config", panel, windows, pair_dir) -> tuple:
    """Read every window's cached pair table, accepting only ones whose key matches.

    Returns ``(tables, problems)``: ``tables`` maps window index -> DataFrame for the
    tables that are present AND current; ``problems`` maps window index -> ``"missing"``
    or ``"stale"`` for the rest. A stale table (built from other data or another
    ``pairs:`` config) is left out of ``tables``, so run_walkforward then refuses the
    run instead of trading pairs the current config would not select.
    """
    from pathlib import Path

    from .pairs import pair_cache_key, read_cached_pair_table

    tables, problems = {}, {}
    for w in windows:
        key = pair_cache_key(formation_slice(panel, w), cfg)
        table, status = read_cached_pair_table(Path(pair_dir) / f"W{w.idx:02d}.csv", key)
        if status == "ok":
            tables[w.idx] = table
        else:
            problems[w.idx] = status
    return tables, problems


def run_walkforward(cfg: "Config", market, pair_tables: dict, progress=None):
    """Run every strategy over every visible window and return the full result set.

    Raises ``ValueError`` if any visible window has no pair table (see
    :func:`missing_pair_tables`): a partial run must never pass for a complete one.

    Returns a dict with ``returns`` (date x strategy), ``events``, ``trades``,
    ``forecasts``, ``windows`` and ``placebo`` (one Sharpe per placebo seed).

    Three efficiency and correctness points:

    * **One forecast pass per (pair, window, interval mode).** A2 needs ``split``, the
      rest need ``aci``, and A5 needs ``regime_aci``. Fitting the model once per mode and
      sharing it across strategies is not just faster -- it guarantees the ablation ladder
      differs *only* in the gate and the sizing, which is the entire point of Section 7.
    * **The placebo draws come from one seeded generator per seed**, and every placebo
      run sees the same pre-drawn uniforms, so the only thing that varies across the 200
      seeds is the random acceptance pattern.
    * **The placebo's acceptance probability is A3's realised acceptance rate in that
      window** (spec Section 7), computed from A3's own event log after A3 has run.
      Because the event universe is now strategy-independent, that rate is a like-for-like
      target rather than an artefact of how often each strategy was in a position.
    """
    import numpy as np
    import pandas as pd

    from .backtest import backtest_pair, portfolio_returns
    from .data import log_returns
    from .metrics import sharpe
    from .pairs import selected_pairs
    from .regime import regime_labels_for_window
    from .strategy import STRATEGIES, get

    panel, index = market.panel, market.index
    rets = log_returns(panel)
    windows = make_windows(panel.index, cfg)
    missing = missing_pair_tables(windows, pair_tables)
    if missing:
        raise ValueError(
            f"{cfg.name}: no pair table for window(s) {missing} of {len(windows)}; "
            f"run scripts/pairs_report.py --config <this config> first")
    keys = [k for k in cfg.strategies if k in STRATEGIES]
    real_keys = [k for k in keys if k != "P_random"]

    out_returns: dict = {k: [] for k in keys}
    all_events: list = []
    all_trades: list = []
    all_forecasts: list = []
    window_rows: list = []
    placebo_sharpes: dict = {}
    all_state_stats: list = []
    needs_regime = any(get(k).interval_mode == "regime_aci" or get(k).regime_multiplier
                       for k in real_keys)

    for w in windows:
        table = pair_tables.get(w.idx)
        if table is None or table.empty:
            continue
        sel = selected_pairs(table)
        if sel.empty:
            window_rows.append({"window": w.idx, "n_pairs": 0,
                                "trade_start": w.trade_start_date,
                                "trade_end": w.trade_end_date})
            continue
        if progress:
            progress(w, len(sel))

        # ---- regimes: fit the HMM on THIS window's formation block ------------------
        # Refitted per window, like every other parameter, and filtered forward so a
        # label at t uses only data up to t (spec 5.6).
        regime_labels = None
        if needs_regime:
            try:
                regime_labels, stats = regime_labels_for_window(index, cfg, w, panel.index)
                stats = stats.copy()
                stats["window"] = w.idx
                all_state_stats.append(stats)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("%s: regime fit failed (%s); A5 will fall back to pooled",
                            w.label(), type(exc).__name__)

        # ---- forecasts: one pass per pair per interval mode ------------------------
        modes = sorted({get(k).interval_mode for k in real_keys if get(k).needs_model})
        fc: dict = {}
        dates = None
        for _, pr in sel.iterrows():
            name = f"{pr['stock_a']}-{pr['stock_b']}"
            frame = build_window_frame(panel, index, w, pr["stock_a"], pr["stock_b"],
                                       float(pr["alpha"]), float(pr["beta"]), cfg,
                                       regime_labels=regime_labels)
            for mode in modes:
                spec_regime = mode == "regime_aci"
                o = run_pair_conformal(frame, cfg, w, mode=mode,
                                       use_regime=spec_regime, label=f"{name}:{mode}")
                fc[(name, mode)] = o
                dates = o.index
                # Keep EVERY interval variant's forecasts, tagged by mode. RQ1 compares
                # C1 (split) vs C2 (aci) vs C3 (regime_aci) overall; RQ3 compares C2 vs
                # C3 in the 20 days after each regime switch. Without the regime label
                # stored alongside, neither slice can be cut later.
                f = o.copy()
                f["pair"] = name
                f["window"] = w.idx
                f["mode"] = mode
                all_forecasts.append(f)

        # ---- strategies ------------------------------------------------------------
        accept_rate = np.nan
        for key in real_keys:
            spec = get(key)
            prs, trades, events = [], [], []
            for _, pr in sel.iterrows():
                name = f"{pr['stock_a']}-{pr['stock_b']}"
                src = fc[(name, spec.interval_mode)] if spec.needs_model else fc[(name, modes[0])]
                r = backtest_pair(src, rets[pr["stock_a"]], rets[pr["stock_b"]],
                                  float(pr["beta"]), spec, cfg, name, w.idx)
                prs.append(r.daily_returns)
                if len(r.trades):
                    trades.append(r.trades)
                if len(r.events):
                    events.append(r.events)
            out_returns[key].append(portfolio_returns(prs, dates, cfg.pairs.K))
            if trades:
                all_trades.append(pd.concat(trades, ignore_index=True))
            if events:
                ev = pd.concat(events, ignore_index=True)
                all_events.append(ev)
                if key == "A3_cp_aci":
                    ruled = ev["gate_ruled"].sum()
                    accept_rate = float(ev["accepted"].sum() / ruled) if ruled else np.nan

        # ---- placebo: A3's acceptance rate, many seeds ------------------------------
        if "P_random" in keys and np.isfinite(accept_rate):
            spec = get("P_random")
            n_seeds = cfg.placebo.n_seeds
            seed_returns = []
            placebo_trades: list = []
            for s_i in range(n_seeds):
                rng = np.random.default_rng(cfg.seed * 100003 + w.idx * 1009 + s_i)
                prs = []
                for _, pr in sel.iterrows():
                    name = f"{pr['stock_a']}-{pr['stock_b']}"
                    src = fc[(name, modes[0])]
                    draws = rng.random(len(src)) < accept_rate
                    r = backtest_pair(src, rets[pr["stock_a"]], rets[pr["stock_b"]],
                                      float(pr["beta"]), spec, cfg, name, w.idx,
                                      placebo_accept=draws)
                    prs.append(r.daily_returns)
                    # Seed 0 is the representative placebo path: its trade ledger is
                    # what `summary.csv` reports, so n_trades is comparable with A3's.
                    if s_i == 0 and r.trades is not None and len(r.trades):
                        placebo_trades.append(r.trades)
                seed_returns.append(portfolio_returns(prs, dates, cfg.pairs.K))
                if s_i == 0:
                    out_returns["P_random"].append(seed_returns[0])
            placebo_sharpes[w.idx] = seed_returns
            if placebo_trades:
                all_trades.append(pd.concat(placebo_trades, ignore_index=True))

        window_rows.append({
            "window": w.idx, "n_pairs": len(sel),
            "trade_start": w.trade_start_date, "trade_end": w.trade_end_date,
            "a3_acceptance_rate": accept_rate,
        })

    returns = pd.DataFrame({k: pd.concat(v) for k, v in out_returns.items() if v})

    # Placebo Sharpe distribution: concatenate each seed's windows into a full series.
    # The per-seed daily series are kept too (``placebo_returns``, one column per seed):
    # the Sharpe distribution alone cannot be re-sliced, and the hold-out (M8) needs a
    # placebo comparison over the hold-out dates only.
    placebo_dist = []
    placebo_cols: Dict[str, pd.Series] = {}
    if placebo_sharpes:
        n_seeds = min(len(v) for v in placebo_sharpes.values())
        for s_i in range(n_seeds):
            series = pd.concat([placebo_sharpes[w][s_i] for w in sorted(placebo_sharpes)])
            placebo_dist.append(sharpe(series))
            placebo_cols[f"seed_{s_i}"] = series

    return {
        "returns": returns,
        "events": pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame(),
        "trades": pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame(),
        "forecasts": pd.concat(all_forecasts) if all_forecasts else pd.DataFrame(),
        "windows": pd.DataFrame(window_rows),
        "state_stats": (pd.concat(all_state_stats, ignore_index=True)
                        if all_state_stats else pd.DataFrame()),
        "placebo_sharpes": np.asarray(placebo_dist, dtype="float64"),
        "placebo_returns": pd.DataFrame(placebo_cols),
    }
