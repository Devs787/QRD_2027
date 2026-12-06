"""Tests for the 30-year figures.

Unit tests check the data-prep functions on synthetic data. Integration tests (skipped
when results/ or the figure data are absent, e.g. on a fresh clone) recompute every
plotted table from its SOURCE CSV independently and compare it with what
scripts/make_30y_figures.py wrote to paper/figures/30y/data/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from racspt import figures_30y as fg

DATA = Path("paper/figures/30y/data")
RUNS = ["us_30y", "us_30y_pit"]


# ---------------------------------------------------------------- unit ----------


def test_coverage_by_year_ignores_unmatured():
    fc = pd.DataFrame({"date": ["2001-01-02", "2001-06-01", "2002-01-02", "2002-01-03"],
                       "mode": "aci", "target": [0.1, 0.1, 0.1, np.nan],
                       "covered": [True, False, True, False]})
    t = fg.coverage_by_year(fc)
    assert t.loc[2001, "aci"] == 0.5 and t.loc[2002, "aci"] == 1.0


def test_calibration_bins_conserve_counts_and_means():
    rng = np.random.default_rng(0)
    pred = pd.DataFrame({"p": rng.random(1000), "y": rng.random(1000) < 0.4})
    t = fg.calibration_bins(pred, "p", "y", 10)
    assert t["n"].sum() == 1000 and (t["n"] == 100).all()
    assert np.isclose((t["realised"] * t["n"]).sum() / 1000, pred["y"].mean())
    assert t["mean_p"].is_monotonic_increasing


def test_equity_compounds_net_returns():
    r = pd.DataFrame({"A": [0.1, -0.1, np.nan]})
    eq = fg.equity_curves(r, ["A"])
    assert np.isclose(eq["A"].iloc[-1], 1.1 * 0.9 - 1)


def test_verdict_lookup_is_exact():
    v = pd.DataFrame({"hypothesis": ["H3a BSS > 0", "H3b x"], "run": ["r", "r"],
                      "pass": [False, True], "value": [-0.1, 0.2]})
    assert fg.verdict_lookup(v, "H3a", "r")["value"] == -0.1
    with pytest.raises(KeyError):
        fg.verdict_lookup(v, "H4", "r")


# ---------------------------------------------------------- integration ----------

needs_outputs = pytest.mark.skipif(
    not DATA.exists() or not Path("results/us_30y/forecasts.csv").exists(),
    reason="figure data or results/ not present (run scripts/make_30y_figures.py)")


@needs_outputs
@pytest.mark.parametrize("run", RUNS)
def test_fig1_matches_forecasts_and_coverage_csv(run):
    plotted = pd.read_csv(DATA / f"fig1_coverage_by_year_{run}.csv", index_col=0)
    fc = pd.read_csv(f"results/{run}/forecasts.csv",
                     usecols=["date", "mode", "target", "covered"])
    fc = fc[fc["target"].notna()].copy()
    # `covered` is NaN for unmatured rows, so pandas reads the column as object dtype
    fc["covered"] = fc["covered"].astype(bool).astype(float)
    fc["year"] = fc["date"].str[:4].astype(int)
    for mode in plotted.columns:
        direct = fc[fc["mode"] == mode].groupby("year")["covered"].mean()
        assert np.allclose(plotted[mode].to_numpy(), direct.reindex(plotted.index).to_numpy())
    # overall coverage implied by the source equals run_walkforward's coverage.csv
    cov = pd.read_csv(f"results/{run}/coverage.csv")
    for mode, var in (("split", "C1_split"), ("aci", "C2_aci"), ("regime_aci", "C3_regime_aci")):
        picp = cov[(cov["variant"] == var) & (cov["slice"] == "overall")]["picp"].iloc[0]
        assert np.isclose(fc[fc["mode"] == mode]["covered"].mean(), picp)


@needs_outputs
@pytest.mark.parametrize("run", RUNS)
def test_fig2_matches_crash_csv(run):
    plotted = pd.read_csv(DATA / f"fig2_covid_weekly_{run}.csv")
    src = pd.read_csv(f"results/{run}/confidence/phase7_crash_weekly.csv")
    for c in ("abs_err", "half_width", "coverage", "n"):
        assert np.allclose(plotted[c], src[c])


@needs_outputs
@pytest.mark.parametrize("run", RUNS)
def test_fig3_matches_coverage_csv(run):
    plotted = pd.read_csv(DATA / f"fig3_regime_coverage_{run}.csv", index_col=0)
    cov = pd.read_csv(f"results/{run}/coverage.csv")
    for reg in ("bull", "sideways", "bear"):
        row = cov[(cov["variant"] == "C3_regime_aci") & (cov["slice"] == f"regime:{reg}")]
        assert np.isclose(plotted.loc[reg, "picp"], row["picp"].iloc[0])
        assert plotted.loc[reg, "n"] == row["n"].iloc[0]


@needs_outputs
@pytest.mark.parametrize("fig,src", [
    ("fig4_pprofit_calibration", "results/research_30y/phases10-16/h3_predictions_{run}_vn.csv"),
    ("fig5_l2_convergence", "results/research_30y/addendum_b/pred_L2_convergence_{run}.csv"),
])
@pytest.mark.parametrize("run", RUNS)
def test_reliability_bins_match_predictions(fig, src, run):
    plotted = pd.read_csv(DATA / f"{fig}_{run}.csv")
    pred = pd.read_csv(src.format(run=run))
    assert plotted["n"].sum() == len(pred)
    w = plotted["n"] / plotted["n"].sum()
    assert np.isclose((plotted["realised"] * w).sum(), pred["win"].astype(float).mean())
    assert np.isclose((plotted["mean_p"] * w).sum(), pred["p_primary"].mean())


@needs_outputs
@pytest.mark.parametrize("run", RUNS)
def test_fig6_final_equity_matches_returns(run):
    plotted = pd.read_csv(DATA / f"fig6_equity_{run}.csv", index_col=0)
    ret = pd.read_csv(f"results/{run}/returns.csv", index_col=0)
    for c in plotted.columns:
        assert np.isclose(plotted[c].iloc[-1], np.prod(1 + ret[c].fillna(0.0)) - 1)
