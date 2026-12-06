"""Walk-forward geometry and the window/frame boundary.

The boundary tests here exist because of a real bug: an earlier API took a bare
``n_formation_rows`` count, and since a pair frame starts MAX_LOOKBACK rows *before* the
formation window, slicing ``frame.iloc[:n]`` slid the whole split backwards and the
backtest traded days the model had trained on. The positions are now resolved by date,
and these tests pin that down.
"""

import numpy as np
import pandas as pd
import pytest

from racspt.config import load_config
from racspt.data import load_panel
from racspt.features import MAX_LOOKBACK
from racspt.pairs import hedge_ratio
from racspt.walkforward import (
    Window,
    build_window_frame,
    formation_slice,
    make_windows,
    pair_window_positions,
    run_pair_conformal,
    trading_slice,
)


@pytest.fixture(scope="module")
def setup():
    cfg = load_config("configs/synthetic.yaml")
    panel = load_panel(cfg.data.cache)
    index = load_panel(cfg.data.index_cache).iloc[:, 0]
    return cfg, panel, index


# --------------------------------------------------------------------------- geometry


def test_window_sizes_and_step(setup):
    cfg, panel, _ = setup
    ws = make_windows(panel.index, cfg, apply_holdout=False)
    for w in ws:
        assert w.n_formation == cfg.windows.formation_days
        assert w.n_trading == cfg.windows.trading_days
        assert w.form_end == w.trade_start          # half-open, adjacent
    for a, b in zip(ws[:-1], ws[1:]):
        assert b.form_start - a.form_start == cfg.windows.step_days


def test_trading_windows_tile_without_overlap_or_gap(setup):
    """Consecutive trading blocks must abut exactly: step == trading_days."""
    cfg, panel, _ = setup
    ws = make_windows(panel.index, cfg, apply_holdout=False)
    for a, b in zip(ws[:-1], ws[1:]):
        assert a.trade_end == b.trade_start, "trading blocks must not overlap or gap"


def test_formation_block_always_precedes_its_trading_block(setup):
    cfg, panel, _ = setup
    for w in make_windows(panel.index, cfg, apply_holdout=False):
        assert w.form_end_date < w.trade_start_date
        assert w.trade_start_date <= w.trade_end_date


def test_holdout_windows_are_removed_not_merely_flagged():
    """A hidden window must be absent from the list: a flag can be forgotten."""
    cfg = load_config("configs/india.yaml")
    panel = load_panel(cfg.data.cache)
    visible = make_windows(panel.index, cfg)                      # cfg.holdout is True
    everything = make_windows(panel.index, cfg, apply_holdout=False)
    assert len(everything) - len(visible) == cfg.windows.holdout_windows
    assert not any(w.is_holdout for w in visible), "a holdout window leaked into the run"
    assert sum(w.is_holdout for w in everything) == cfg.windows.holdout_windows
    # The visible run must end before the held-out period begins.
    first_holdout = next(w for w in everything if w.is_holdout)
    assert visible[-1].trade_end_date < first_holdout.trade_start_date


def test_short_tail_is_dropped_not_traded_short(setup):
    cfg, panel, _ = setup
    ws = make_windows(panel.index, cfg, apply_holdout=False)
    leftover = len(panel) - (ws[-1].form_start + cfg.windows.formation_days
                             + cfg.windows.trading_days)
    assert 0 <= leftover < cfg.windows.step_days
    assert all(w.n_trading == cfg.windows.trading_days for w in ws)


def test_too_little_data_raises(setup):
    cfg, _, _ = setup
    short = pd.bdate_range("2020-01-01", periods=cfg.windows.formation_days + 10)
    with pytest.raises(ValueError, match="need at least"):
        make_windows(short, cfg)


def test_slices_match_the_stored_dates(setup):
    cfg, panel, _ = setup
    w = make_windows(panel.index, cfg)[3]
    f, t = formation_slice(panel, w), trading_slice(panel, w)
    assert f.index[0] == w.form_start_date and f.index[-1] == w.form_end_date
    assert t.index[0] == w.trade_start_date and t.index[-1] == w.trade_end_date
    assert len(f) == cfg.windows.formation_days
    assert len(t) == cfg.windows.trading_days
    assert f.index.intersection(t.index).empty, "formation and trading must be disjoint"


# ------------------------------------------------------------------- frame boundary


def _frame(cfg, panel, index, w, a="P1A", b="P1B"):
    la = np.log(panel[a].to_numpy()[w.form_start : w.form_end])
    lb = np.log(panel[b].to_numpy()[w.form_start : w.form_end])
    alpha, beta = hedge_ratio(la, lb)
    return build_window_frame(panel, index, w, a, b, alpha, beta, cfg)


def test_positions_are_resolved_by_date_not_by_count(setup):
    """The regression test for the bug: warm-up rows must not be counted as formation."""
    cfg, panel, index = setup
    w = make_windows(panel.index, cfg)[1]
    frame = _frame(cfg, panel, index, w)
    form_lo, form_hi, trade_lo, trade_hi = pair_window_positions(frame, w)

    assert frame.index[form_lo] == w.form_start_date
    assert frame.index[form_hi - 1] == w.form_end_date
    assert frame.index[trade_lo] == w.trade_start_date
    assert frame.index[trade_hi - 1] == w.trade_end_date

    # The frame carries warm-up rows BEFORE the formation window; a naive
    # frame.iloc[:n_formation] would have swallowed them.
    assert form_lo > 0, "expected warm-up rows ahead of the formation window"
    assert form_lo != 0 or len(frame) == form_hi - form_lo + (trade_hi - trade_lo)


def test_warmup_history_exists_and_does_not_shorten_the_window(setup):
    cfg, panel, index = setup
    for w in make_windows(panel.index, cfg)[1:5]:
        frame = _frame(cfg, panel, index, w)
        form_lo, form_hi, trade_lo, trade_hi = pair_window_positions(frame, w)
        # Every window day survived feature warm-up.
        assert form_hi - form_lo == cfg.windows.formation_days
        assert trade_hi - trade_lo == cfg.windows.trading_days


def test_a_frame_that_misses_the_window_is_rejected(setup):
    cfg, panel, index = setup
    ws = make_windows(panel.index, cfg)
    frame = _frame(cfg, panel, index, ws[1])
    with pytest.raises(ValueError, match="no formation rows|no trading rows"):
        pair_window_positions(frame, ws[8])          # a much later window
    # A hole punched inside the TRADING window is a hard error: the backtest marks a
    # position every trading day, so a missing day would inflate per-day returns.
    _, _, trade_lo, trade_hi = pair_window_positions(frame, ws[1])
    holed = frame.drop(frame.index[(trade_lo + trade_hi) // 2])
    with pytest.raises(ValueError, match="missing days inside the trading window"):
        pair_window_positions(holed, ws[1])

    # A hole in the FORMATION block only degrades the model, so it warns and proceeds.
    short_form = frame.drop(frame.index[trade_lo // 2])
    form_lo, form_hi, _, _ = pair_window_positions(short_form, ws[1])
    assert form_hi - form_lo == ws[1].n_formation - 1


def test_run_pair_conformal_trades_exactly_the_trading_window(setup):
    cfg, panel, index = setup
    w = make_windows(panel.index, cfg)[2]
    out = run_pair_conformal(_frame(cfg, panel, index, w), cfg, w)
    assert len(out) == cfg.windows.trading_days
    assert out.index[0] == w.trade_start_date
    assert out.index[-1] == w.trade_end_date
    assert out.attrs["n_formation_rows"] == cfg.windows.formation_days
    # Not one traded day may fall inside the formation block.
    assert (out.index > w.form_end_date).all()


# ----------------------------------------------------------------------- determinism


def test_two_identical_runs_give_identical_results(setup):
    """Same config, same data -> bit-identical output (spec Section 11: seeds from config)."""
    cfg, panel, index = setup
    w = make_windows(panel.index, cfg)[2]
    frame = _frame(cfg, panel, index, w)
    a = run_pair_conformal(frame, cfg, w, mode="aci")
    b = run_pair_conformal(frame, cfg, w, mode="aci")
    pd.testing.assert_frame_equal(a, b)


def test_every_window_has_full_warmup_history(setup):
    """No window may start before the feature warm-up is available.

    This is the guard for the W00 problem: with `warmup=0` the first formation window
    starts at row 0, has no earlier prices to warm the 81-day rolling features from, and
    trains on ~425 rows instead of 504 -- a 16% smaller training set than every other
    window, which quietly makes its metrics incomparable.
    """
    cfg, panel, index = setup
    for w in make_windows(panel.index, cfg, apply_holdout=False):
        assert w.form_start >= MAX_LOOKBACK, (
            f"{w.label()} starts at row {w.form_start}, inside the {MAX_LOOKBACK}-row "
            f"warm-up region"
        )


def test_all_windows_keep_full_formation_length_on_real_data():
    """End to end: no window warns about short history on either real market."""
    for market in ("india", "us"):
        cfg = load_config(f"configs/{market}.yaml")
        panel = load_panel(cfg.data.cache)
        if panel.empty:
            pytest.skip(f"{market} not downloaded")
        idx = load_panel(cfg.data.index_cache).iloc[:, 0]
        ws = make_windows(panel.index, cfg)
        a, b = panel.columns[0], panel.columns[1]
        for w in (ws[0], ws[len(ws) // 2], ws[-1]):
            frame = build_window_frame(panel, idx, w, a, b, 0.0, 1.0, cfg)
            form_lo, form_hi, trade_lo, trade_hi = pair_window_positions(frame, w)
            assert form_hi - form_lo == cfg.windows.formation_days, (
                f"{market} {w.label()}: {form_hi - form_lo} formation rows"
            )
            assert trade_hi - trade_lo == cfg.windows.trading_days


# ------------------------------------------------------------- pair-table completeness


def test_missing_pair_tables_are_reported_and_empty_ones_are_not(setup):
    """No table = pairs_report never ran for that window; an EMPTY table is a real result."""
    from racspt.walkforward import missing_pair_tables
    cfg, panel, _ = setup
    windows = make_windows(panel.index, cfg)
    tables = {w.idx: pd.DataFrame({"pair": ["A-B"]}) for w in windows}
    assert missing_pair_tables(windows, tables) == []
    tables[windows[1].idx] = pd.DataFrame()          # ran, selected nothing: fine
    del tables[windows[3].idx]                       # never ran: missing
    del tables[windows[0].idx]
    assert missing_pair_tables(windows, tables) == [windows[0].idx, windows[3].idx]


def test_run_walkforward_refuses_a_partial_set_of_pair_tables(setup):
    """A partial run must fail loudly, not silently drop periods from every metric."""
    from types import SimpleNamespace
    from racspt.walkforward import run_walkforward
    cfg, panel, index = setup
    market = SimpleNamespace(panel=panel, index=index)
    windows = make_windows(panel.index, cfg)
    tables = {w.idx: pd.DataFrame({"pair": ["A-B"]}) for w in windows[1:]}
    with pytest.raises(ValueError, match=r"no pair table for window\(s\) \[0\]"):
        run_walkforward(cfg, market, tables)


def test_vol_norm_interval_scales_with_origin_sigma(setup):
    """score=vol_norm: half-width / sigma_t equals the normalised quantile q_n."""
    import dataclasses

    import numpy as np

    cfg, panel, index = setup
    w = make_windows(panel.index, cfg)[2]
    frame = _frame(cfg, panel, index, w)
    base = run_pair_conformal(frame, cfg, w, mode="split")
    vcfg = dataclasses.replace(cfg, conformal=dataclasses.replace(cfg.conformal,
                                                                  score="vol_norm"))
    vn = run_pair_conformal(frame, vcfg, w, mode="split")
    # point forecasts are untouched by the score
    assert np.allclose(base["y_hat"], vn["y_hat"])
    # split mode, first h days: no residual has matured yet, so q_n is constant and the
    # half-width must be exactly proportional to the day's sigma
    h = cfg.features.horizon
    ratio = (vn["q"] / vn["spread_volatility"]).iloc[:h].to_numpy()
    assert np.allclose(ratio, ratio[0])
    # the abs interval is constant over the same days: the two scores really differ
    assert np.allclose(base["q"].iloc[:h], base["q"].iloc[0])
    assert not np.allclose(vn["q"].iloc[:h], vn["q"].iloc[0])
