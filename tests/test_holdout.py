"""M8 hold-out tooling: window cut, slicing, regime labels, derived config."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from racspt.config import load_config
from racspt.holdout import (
    coverage_ci,
    daily_regime,
    holdout_span,
    holdout_window_ids,
    placebo_table,
    regime_performance,
    slice_tables,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_holdout_module():
    spec = importlib.util.spec_from_file_location("run_holdout", ROOT / "scripts/run_holdout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _windows(n=5):
    starts = pd.bdate_range("2020-01-01", periods=n * 10, freq="B")[::10]
    return pd.DataFrame({"window": range(n), "trade_start": starts,
                         "trade_end": starts + pd.offsets.BDay(9)})


def test_holdout_ids_are_the_last_windows_in_order():
    assert holdout_window_ids(_windows(5), 2) == [3, 4]
    with pytest.raises(ValueError):
        holdout_window_ids(_windows(2), 2)          # nothing left for development


def test_slice_keeps_only_holdout_rows():
    w = _windows(4)
    ids = holdout_window_ids(w, 2)
    start, end = holdout_span(w, ids)
    days = pd.bdate_range(w["trade_start"].min(), w["trade_end"].max())
    tables = {"returns": pd.DataFrame({"A": np.arange(len(days), dtype=float)}, index=days),
              "events": pd.DataFrame({"window": [0, 1, 2, 3, 3]})}
    out = slice_tables(tables, ids, start, end)
    assert set(out["events"]["window"]) == {2, 3}
    assert out["returns"].index.min() == start and out["returns"].index.max() == end
    assert len(out["returns"]) == 20


def test_daily_regime_refuses_conflicting_labels():
    fc = pd.DataFrame({"date": ["2020-01-01", "2020-01-01", "2020-01-02"],
                       "regime": ["bull", "bull", "bear"]})
    assert daily_regime(fc).to_dict() == {pd.Timestamp("2020-01-01"): "bull",
                                          pd.Timestamp("2020-01-02"): "bear"}
    fc.loc[1, "regime"] = "bear"
    with pytest.raises(ValueError):
        daily_regime(fc)


def test_regime_performance_splits_days():
    idx = pd.bdate_range("2020-01-01", periods=4)
    ret = pd.DataFrame({"A": [0.01, 0.01, -0.02, 0.0]}, index=idx)
    reg = pd.Series(["bull", "bull", "bear", "bear"], index=idx)
    rp = regime_performance(ret, reg).set_index("regime")
    assert rp.loc["bull", "n_days"] == 2 and rp.loc["bull", "total_log_return"] == 0.02
    assert rp.loc["bear", "total_log_return"] == pytest.approx(-0.02)


def test_coverage_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    n = 400
    fc = pd.DataFrame({"pair": np.repeat(list("abcd"), n // 4), "window": 0,
                       "target": rng.normal(size=n), "lower": -1.645, "upper": 1.645})
    lo, hi = coverage_ci(fc, n_boot=500, seed=1)
    picp = ((fc["lower"] <= fc["target"]) & (fc["target"] <= fc["upper"])).mean()
    assert lo <= picp <= hi


def test_placebo_table_uses_the_given_dates_only():
    idx = pd.bdate_range("2020-01-01", periods=50)
    rng = np.random.default_rng(3)
    plc = pd.DataFrame(rng.normal(0, 0.01, size=(50, 20)), index=idx)
    ret = pd.DataFrame({"A3_cp_aci": plc.max(axis=1)}, index=idx)   # beats every seed
    assert placebo_table(ret, plc)["placebo_pct"] == 100.0


@pytest.mark.parametrize("market", ["india", "us"])
def test_derived_holdout_config_changes_only_holdout_and_name(market, tmp_path):
    mod = _run_holdout_module()
    src = (ROOT / f"configs/{market}.yaml").read_text(encoding="utf-8")
    derived = mod.derive_config(src, market)
    changed = [(a, b) for a, b in zip(src.splitlines(), derived.splitlines()) if a != b]
    assert len(changed) == 2
    p = tmp_path / "c.yaml"
    p.write_text(derived, encoding="utf-8")
    a, b = load_config(ROOT / f"configs/{market}.yaml"), load_config(p)
    assert (a.holdout, b.holdout) == (True, False)
    assert b.name == f"{market}_holdout"
    assert (a.pairs, a.features, a.model, a.conformal, a.regime, a.trade, a.seed) == \
           (b.pairs, b.features, b.model, b.conformal, b.regime, b.trade, b.seed)


def test_preflight_refuses_without_tag_dirty_tree_or_a_second_run(tmp_path):
    pf = _run_holdout_module().preflight
    assert "not tagged" in pf(["india"], [], False, tmp_path)
    assert "not tagged" in pf(["india"], ["v0.9"], False, tmp_path)
    assert "modified" in pf(["india"], ["v1.0-frozen"], True, tmp_path)
    assert pf(["india", "us"], ["v1.0-frozen"], False, tmp_path) is None
    (tmp_path / "us").mkdir()
    assert "already been run" in pf(["india", "us"], ["v1.0-frozen"], False, tmp_path)
