"""Step 5 report/audit: the audit must CATCH planted double counting, not just pass."""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from racspt import cost_sensitivity as cs
from racspt.backtest import backtest_pair, portfolio_returns
from racspt.config import load_config
from racspt.strategy import STRATEGIES

from test_execution import BETA, _data


def _run(delay=1, fee=0.005):
    cfg = load_config("configs/synthetic.yaml")
    cfg = dataclasses.replace(cfg, execution=dataclasses.replace(
        cfg.execution, enabled=True, delay_days=delay, borrow_fee_annual=fee))
    fc, ra, rb = _data()
    rets, trs, evs = {}, [], []
    for key in ("A0_zscore", "A3_cp_aci"):
        r = backtest_pair(fc, ra, rb, BETA, STRATEGIES[key], cfg, pair_name="X-Y", window=0)
        rets[key] = portfolio_returns([r.daily_returns], fc.index, cfg.pairs.K)
        trs.append(r.trades)
        evs.append(r.events)
    run = {"returns": pd.DataFrame(rets), "trades": pd.concat(trs, ignore_index=True),
           "events": pd.concat(evs, ignore_index=True),
           "placebo": pd.Series(np.linspace(-1, 1, 21))}
    return run, cfg, fc.index


def test_audit_passes_on_clean_run():
    run, cfg, cal = _run()
    rows = cs.audit_costs(run, cfg, cal)
    assert all(r["ok"] for r in rows), rows


def test_audit_catches_cost_charged_twice_to_daily_returns():
    run, cfg, cal = _run()
    t = run["trades"].iloc[0]
    run["returns"].loc[t["entry_date"], t["strategy"]] -= 3.5e-4 * t["weight"] / cfg.pairs.K
    rows = cs.audit_costs(run, cfg, cal)
    assert not rows[0]["ok"]


def test_audit_catches_wrong_trade_cost():
    run, cfg, cal = _run()
    run["trades"].loc[0, "cost_trading"] *= 2
    bad = [r for r in cs.audit_costs(run, cfg, cal) if not r["ok"]]
    assert any("cost_trading" in r["check"] for r in bad)


def test_audit_catches_missing_delay():
    run, cfg, cal = _run(delay=0)
    cfg1 = dataclasses.replace(cfg, execution=dataclasses.replace(cfg.execution, delay_days=1))
    bad = [r for r in cs.audit_costs(run, cfg1, cal) if not r["ok"]]
    assert any("fills" in r["check"] for r in bad)


def test_assumptions_round_trip_is_twice_per_side():
    _, cfg, _ = _run()
    a = cs.assumptions(cfg, "x")
    assert np.isclose(a["round_trip_bp"], 2 * a["per_side_bp"])
    assert np.isclose(a["per_side_bp"], a["commission_bp_side"] + a["half_spread_bp_side"]
                      + a["slippage_bp_side"])
    frozen = cs.assumptions(load_config("configs/synthetic.yaml"), "frozen")
    assert frozen["slippage_bp_side_charged"] == 0.0


def test_strategy_table_has_all_signal_row_and_gated_tests():
    run, _, _ = _run()
    t = cs.strategy_table(run, "u", "s", n_boot=200, seed=0)
    assert "ALL_SIGNALS_cf" in set(t["strategy"])
    # synthetic A3 may take no trades (Sharpe NaN), so check the columns exist
    assert {"placebo_pct", "sel_diff", "trade_p_gt0"} <= set(t.columns)
    assert t.loc[t["strategy"] == "A0_zscore", "trade_p_gt0"].notna().all()


# ------------------------------------------------------------- integration ----------

OUT = Path("results/research_30y/step5_costs_v1")


@pytest.mark.skipif(not (OUT / "cost_audit.csv").exists(), reason="Step 5 runs not present")
def test_saved_audit_all_pass():
    assert pd.read_csv(OUT / "cost_audit.csv")["ok"].all()


@pytest.mark.skipif(not (OUT / "cost_sensitivity.csv").exists(), reason="Step 5 runs not present")
def test_frozen_rows_match_frozen_summary():
    """The report's frozen rows must equal what run_walkforward wrote back then."""
    tab = pd.read_csv(OUT / "cost_sensitivity.csv")
    for u in ("us_30y", "us_30y_pit"):
        s = pd.read_csv(f"results/{u}/summary.csv", index_col=0)
        f = tab[(tab["universe"] == u) & (tab["scenario"] == "frozen")].set_index("strategy")
        for k in s.index:
            assert np.isclose(f.loc[k, "sharpe"], s.loc[k, "sharpe"])
            assert f.loc[k, "n_trades"] == s.loc[k, "n_trades"]
