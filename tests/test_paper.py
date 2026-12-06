"""Step 9 paper-trading infrastructure: ledger immutability, duplicates, validation,
geometry, manifest checks, and (with cached data) determinism + no look-ahead.

The full-window equivalence with the walk-forward is scripts/paper_replay_check.py.
"""

import dataclasses
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from racspt import paper as pp
from racspt.config import load_config


def _tables(date, pairs=("A-B", "C-D")):
    d = pd.Timestamp(date)
    return {
        "predictions": pd.DataFrame({"prediction_id": [f"{d.date()}|{p}" for p in pairs],
                                     "date": d, "pair": list(pairs), "decision": "NO_TRADE"}),
        "fills": pd.DataFrame(),
        "trade_outcomes": pd.DataFrame(),
        "interval_outcomes": pd.DataFrame({"prediction_id": [f"x{date}"], "regime": ["bull"],
                                           "matured_date": [d], "covered": [True]}),
    }


# ----------------------------------------------------------------------- ledger -----


def test_ledger_write_once_and_chain(tmp_path):
    lg = pp.Ledger(tmp_path)
    lg.write_day(pd.Timestamp("2026-12-07"), _tables("2026-12-07"), "log")
    lg.write_day(pd.Timestamp("2026-12-08"), _tables("2026-12-08"), "log")
    assert lg.verify() == []
    assert len(lg.read_all("predictions")) == 4
    with pytest.raises(pp.LedgerError):                    # same day again
        lg.write_day(pd.Timestamp("2026-12-08"), _tables("2026-12-08"), "log")
    with pytest.raises(pp.LedgerError):                    # back-dated day
        lg.write_day(pd.Timestamp("2026-12-04"), _tables("2026-12-04"), "log")
    f = tmp_path / "days/2026-12-07/predictions.csv"
    assert not os.access(f, os.W_OK) or os.geteuid() == 0  # read-only on disk


def test_ledger_detects_edit_delete_and_stray_day(tmp_path):
    lg = pp.Ledger(tmp_path)
    for d in ("2026-12-07", "2026-12-08"):
        lg.write_day(pd.Timestamp(d), _tables(d), "log")
    f = tmp_path / "days/2026-12-07/predictions.csv"
    f.chmod(0o644)
    f.write_text(f.read_text().replace("NO_TRADE", "BUY_SPREAD", 1))
    assert any("modified" in p for p in lg.verify())
    (tmp_path / "days/2026-12-08/fills.csv").chmod(0o644)
    (tmp_path / "days/2026-12-08/fills.csv").unlink()
    assert any("missing" in p for p in lg.verify())
    (tmp_path / "days/2026-12-09").mkdir()
    assert any("not in the chain" in p for p in lg.verify())


def test_ledger_detects_chain_tampering(tmp_path):
    lg = pp.Ledger(tmp_path)
    for d in ("2026-12-07", "2026-12-08"):
        lg.write_day(pd.Timestamp(d), _tables(d), "log")
    c = pd.read_csv(lg.chain_path, dtype=str)
    c = c.iloc[[1]]                                       # drop the first day's link
    c.to_csv(lg.chain_path, index=False)
    assert any("chain broken" in p for p in lg.verify())


def test_duplicates_refused(tmp_path):
    lg = pp.Ledger(tmp_path)
    t = _tables("2026-12-07", pairs=("A-B", "A-B"))
    with pytest.raises(pp.LedgerError, match="duplicate"):
        lg.write_day(pd.Timestamp("2026-12-07"), t, "log")
    assert not (tmp_path / "days/2026-12-07").exists()   # nothing half-written
    lg.write_day(pd.Timestamp("2026-12-07"), _tables("2026-12-07"), "log")
    t2 = _tables("2026-12-08")
    t2["interval_outcomes"]["prediction_id"] = ["x2026-12-07"]   # already recorded
    with pytest.raises(pp.LedgerError, match="already recorded"):
        lg.write_day(pd.Timestamp("2026-12-08"), t2, "log")


# ------------------------------------------------------------- geometry / data -----


def test_paper_window_tiles_from_start():
    cfg = load_config("configs/us_30y_xbase.yaml")
    cal = pd.bdate_range("2020-01-01", periods=1200)
    start = cal[800]
    w0 = pp.paper_window(cal, start, cal[800], cfg)
    assert (w0.idx, w0.trade_start, w0.trade_end, w0.form_start) == (0, 800, 801, 296)
    w1 = pp.paper_window(cal, start, cal[800 + 126], cfg)
    assert (w1.idx, w1.trade_start, w1.n_formation) == (1, 926, 504)
    assert pp.paper_window(cal, start, cal[925], cfg).idx == 0
    with pytest.raises(ValueError):
        pp.paper_window(cal, start, cal[799], cfg)
    with pytest.raises(ValueError):                       # not enough history
        pp.paper_window(cal, cal[300], cal[300], cfg)


def _panel(n=700, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2023-01-02", periods=n)
    p = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 3)), axis=0)),
                     index=d, columns=["A", "B", "C"])
    i = pd.Series(4000 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=d, name="^GSPC")
    return p, i


VAL = {"max_abs_log_return": 0.4, "revision_tol": 1e-6, "max_revision_frac": 0.01}


def test_validation_passes_clean_and_flags_problems():
    p, i = _panel()
    asof = p.index[-1]
    ok = pp.validate_snapshot(p, i, asof, p.index[-2], 600, p, VAL)
    assert all(r["severity"] == "ok" for r in ok), ok
    bad = p.copy()
    bad.iloc[-1, 0] *= 2.0                                # +69% log jump
    assert any(r["severity"] == "error" for r in pp.validate_snapshot(
        bad, i, asof, None, 600, None, VAL))
    r = pp.validate_snapshot(p, i, asof, asof, 600, None, VAL)   # rerun of same day
    assert any(x["check"] == "asof after last ledger day" and x["severity"] == "error" for x in r)
    r = pp.validate_snapshot(p.iloc[:-1], i, asof, None, 600, None, VAL)   # stale data
    assert any(x["check"] == "snapshot ends at asof" and x["severity"] == "error" for x in r)
    rev = p.copy()
    rev.iloc[:300] *= np.exp(np.random.default_rng(1).normal(0, 0.01, (300, 3)))
    r = pp.validate_snapshot(p, i, asof, None, 600, rev, VAL)
    assert any(x["severity"] == "warning" for x in r)


def test_prepare_snapshot_never_drops_a_ticker():
    p, i = _panel()
    _, _, issues = pp.prepare_snapshot(p.drop(columns="C"), i, ["A", "B", "C"], 3)
    assert issues and issues[0]["severity"] == "error"
    q = p.copy()
    q.iloc[100:102, 1] = np.nan                           # 2-day gap: filled forward
    out, _, issues = pp.prepare_snapshot(q, i, ["A", "B", "C"], 3)
    assert not issues and out.shape == p.shape and out.iloc[101, 1] == p.iloc[99, 1]


def test_past_regime_coverage_is_strictly_before_asof():
    prior = pd.DataFrame({"regime": ["bull", "bear"], "n": [10, 4], "n_covered": [9, 2]})
    past = pd.DataFrame({"regime": ["bull", "bull"], "covered": [False, False],
                         "matured_date": ["2026-12-07", "2026-12-08"]})
    c = pp.past_regime_coverage(prior, past, pd.Timestamp("2026-12-08"))
    assert c["bull"] == (9 / 11, 11) and c["bear"] == (0.5, 4)


def test_manifest_check_detects_changes(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "m.py").write_text("x = 1\n")
    strat = tmp_path / "s.yaml"
    strat.write_text("a: 1\n")
    pcfg = tmp_path / "p.yaml"
    pcfg.write_text(f"strategy_config: {strat}\nledger_dir: {tmp_path / 'led'}\n")
    man = {"paper_config_sha": pp.sha256_path(pcfg), "strategy_config_sha": pp.sha256_path(strat),
           "code_sha": pp.code_sha(src)}
    assert pp.check_manifest(man, pcfg, src) == []
    (src / "m.py").write_text("x = 2\n")
    strat.write_text("a: 2\n")
    bad = pp.check_manifest(man, pcfg, src)
    assert len(bad) == 2
    (tmp_path / "led").mkdir()
    (tmp_path / "led/regime_prior.csv").write_text("regime,n,n_covered\n")
    man["regime_prior_sha"] = pp.sha256_path(tmp_path / "led/regime_prior.csv")
    (tmp_path / "led/regime_prior.csv").write_text("regime,n,n_covered\nbull,1,1\n")
    assert any("artefact" in b for b in pp.check_manifest(man, pcfg, src))
    pp.write_manifest(tmp_path / "led/MANIFEST.json", man)
    with pytest.raises(pp.LedgerError):
        pp.write_manifest(tmp_path / "led/MANIFEST.json", man)


# ---------------------------------------------------------- real-data checks -----

HIST = Path("results/research_30y/step5_costs_v1/us_30y_xbase/forecasts.csv")
needs_data = pytest.mark.skipif(
    not HIST.exists() or not Path("data/raw/historical_30y/us_30y.csv").exists(),
    reason="cached 30y data / Step 5 run not present")


@pytest.fixture(scope="module")
def market_w50():
    from racspt.data import load_market
    from racspt.walkforward import make_windows
    cfg = load_config("configs/paper/us_30y_pt_v1.yaml")
    m = load_market(cfg)
    w = [x for x in make_windows(m.panel.index, cfg) if x.idx == 50][0]
    table = pd.read_csv("results/pairs/us_30y_xbase/W50.csv")
    fz = pp.Frozen(cfg, "A5_racspt", "regime_aci", None, None, np.nan,
                   pd.DataFrame({"regime": ["bull"], "n": [1], "n_covered": [1]}))
    return m, w, table, fz


@needs_data
def test_run_day_deterministic_and_ignores_future_rows(market_w50):
    m, w, table, fz = market_w50
    d = m.panel.index[w.trade_start + 30]
    a = pp.run_day(m.panel, m.index, d, w.trade_start_date, table, fz)
    b = pp.run_day(m.panel.loc[:d], m.index.loc[:d], d, w.trade_start_date, table, fz)
    for k in pp.DAY_FILES:
        pd.testing.assert_frame_equal(a[k], b[k])          # future rows change nothing
    c = pp.run_day(m.panel, m.index, d, w.trade_start_date, table, fz)
    pd.testing.assert_frame_equal(a["predictions"], c["predictions"])


@needs_data
def test_run_day_matches_walkforward_on_sampled_days(market_w50):
    m, w, table, fz = market_w50
    fc = pd.read_csv(HIST, parse_dates=["date"])
    fc = fc[(fc["window"] == 50) & (fc["mode"] == "regime_aci")].set_index(["date", "pair"])
    for k in (0, 63, 125):
        d = m.panel.index[w.trade_start + k]
        p = pp.run_day(m.panel, m.index, d, w.trade_start_date, table, fz)["predictions"]
        p = p.set_index(["date", "pair"])
        assert np.allclose(p["upper_90"], fc.loc[p.index, "upper"])
        assert np.allclose(p["alpha_t"], fc.loc[p.index, "alpha_t"])
        assert (p["regime"] == fc.loc[p.index, "regime"]).all()


@needs_data
def test_paper_strategy_config_is_the_step5_base_config():
    assert Path("configs/paper/us_30y_pt_v1.yaml").read_bytes() == \
        Path("configs/us_30y_xbase.yaml").read_bytes()
    cfg = load_config("configs/paper/us_30y_pt_v1.yaml")
    assert cfg.execution.enabled and cfg.execution.delay_days == 1
    with pytest.raises(ValueError):
        off = dataclasses.replace(cfg, execution=dataclasses.replace(cfg.execution, enabled=False))
        pp.run_day(pd.DataFrame(), pd.Series(dtype=float), pd.Timestamp("2020-01-01"),
                   pd.Timestamp("2020-01-01"), pd.DataFrame(),
                   pp.Frozen(off, "A5_racspt", "regime_aci", None, None, 0.0, pd.DataFrame()))
