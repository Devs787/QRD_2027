"""Step 5 / Step 9 figures: every plotted table must equal its source CSV.

Skipped when the outputs are absent (fresh clone); run scripts/make_step5_figures.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA = Path("paper/figures/step5/data")
S5 = Path("results/research_30y/step5_costs_v1")
pytestmark = pytest.mark.skipif(not DATA.exists() or not (S5 / "cost_sensitivity.csv").exists(),
                                reason="Step 5 figures/results not present")
RUNS = ["us_30y", "us_30y_pit"]


@pytest.mark.parametrize("u", RUNS)
def test_fig7_sharpe_matches_report_and_summary(u):
    plotted = pd.read_csv(DATA / f"fig7_sharpe_{u}.csv", index_col=0)
    tab = pd.read_csv(S5 / "cost_sensitivity.csv")
    for scen in plotted.index:
        for s in plotted.columns:
            v = tab[(tab.universe == u) & (tab.scenario == scen) & (tab.strategy == s)]["sharpe"]
            assert np.isclose(plotted.loc[scen, s], v.iloc[0])
    summ = pd.read_csv(S5 / f"{u}_xbase/summary.csv", index_col=0)   # run_walkforward's own
    assert np.isclose(plotted.loc["xbase", "A5_racspt"], summ.loc["A5_racspt", "sharpe"])


@pytest.mark.parametrize("u", RUNS)
def test_fig8_final_equity_matches_returns(u):
    plotted = pd.read_csv(DATA / f"fig8_equity_A5_{u}.csv", index_col=0)
    for s in plotted.columns:
        d = Path(f"results/{u}") if s == "frozen" else S5 / f"{u}_{s}"
        r = pd.read_csv(d / "returns.csv", index_col=0)["A5_racspt"].fillna(0.0)
        assert np.isclose(plotted[s].iloc[-1], np.prod(1 + r) - 1)


def test_fig9_signal_counts_match_events():
    t = pd.read_csv(DATA / "fig9_delay_effect.csv")
    for u in RUNS:
        ev = pd.read_csv(S5 / f"{u}_xbase_d0/events.csv")
        ev = ev[ev.strategy == "A5_racspt"]
        row = t[(t.universe == u) & (t.group == "all z-signals")].iloc[0]
        assert row["n"] == len(ev)
        acc = t[(t.universe == u) & (t.group != "all z-signals")].iloc[0]
        assert acc["n"] == int(ev["accepted"].sum())
        assert acc["ci_low"] < acc["mean_bp"] < acc["ci_high"]


def test_fig11_checks_all_pass_and_forecasts_identical():
    chk = pd.read_csv(DATA / "fig11_replay_checks.csv")
    assert chk["ok"].all() and len(chk) == 18
    ex = pd.read_csv(DATA / "fig11_replay_example.csv")
    assert np.allclose(ex["y_hat"], ex["y_hat_walkforward"])
    assert np.allclose(ex["upper_90"], ex["upper_walkforward"])
