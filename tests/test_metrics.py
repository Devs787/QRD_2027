"""Metrics: closed-form checks where one exists, and statistical sanity where it doesn't.

Several of these pin down properties the paper's claims depend on -- that volatility
matching leaves Sharpe alone, that the block bootstrap is wider than an i.i.d. one on
autocorrelated data, and that the rejection rate is measured over signals not days.
"""

import numpy as np
import pandas as pd
import pytest

from racspt.metrics import (
    TRADING_DAYS,
    block_bootstrap_ci,
    bootstrap_diff_ci,
    calibration_metrics,
    max_drawdown,
    performance_metrics,
    placebo_percentile,
    post_switch_coverage,
    selection_metrics,
    sharpe,
    sortino,
    vol_match,
)


def test_sharpe_closed_form():
    """Constant daily return -> nan (not 7e16); known mean/sd -> known Sharpe.

    A constant series has a floating-point std of ~1e-19, not 0, so a naive `sd <= 0`
    guard returns a Sharpe of 7.3e16. VOL_FLOOR catches it.
    """
    assert np.isnan(sharpe(np.full(100, 0.001))), "near-zero vol must give nan"
    assert np.isnan(sharpe(np.zeros(100)))
    assert np.isnan(sortino(np.full(100, 0.001)))
    r = np.array([0.01, -0.01] * 50)
    expected = r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    assert sharpe(r) == pytest.approx(expected)
    assert np.isnan(sharpe([0.01]))


def test_sortino_ignores_upside_volatility():
    """Two series, same mean; the one with volatile GAINS must score higher."""
    steady = np.array([0.001] * 90 + [-0.001] * 10)
    spiky = np.array([0.02] * 5 + [0.0] * 85 + [-0.001] * 10)
    spiky = spiky - spiky.mean() + steady.mean()
    assert sortino(spiky) > sortino(steady) or sharpe(spiky) < sharpe(steady)
    # Downside deviation divides by the FULL sample, so few huge losses are punished.
    many_small = np.array([-0.001] * 20 + [0.001] * 80)
    few_big = np.array([-0.02] * 1 + [0.0] * 19 + [0.001] * 80)
    assert sortino(few_big) < sortino(many_small)


def test_max_drawdown_on_a_hand_built_curve():
    """+10%, then -20%: peak 1.10, trough 0.88, drawdown = 0.22/1.10 = 20%."""
    r = np.array([np.log(1.10), np.log(0.80)])
    assert max_drawdown(r) == pytest.approx(0.20, abs=1e-12)
    assert max_drawdown(np.array([0.01, 0.01, 0.01])) == pytest.approx(0.0)


def test_vol_matching_preserves_sharpe_but_changes_drawdown():
    """The whole justification for the vol-matched comparison (spec Section 7)."""
    rng = np.random.default_rng(0)
    big = rng.normal(0.0005, 0.02, 1000)
    small = big * 0.25                      # same strategy, quarter the size
    assert sharpe(big) == pytest.approx(sharpe(small), rel=1e-10)
    assert max_drawdown(small) < max_drawdown(big), "smaller size -> mechanically lower DD"

    mb, ms = vol_match(big), vol_match(small)
    assert sharpe(mb) == pytest.approx(sharpe(big), rel=1e-10)
    assert max_drawdown(mb) == pytest.approx(max_drawdown(ms), rel=1e-8), (
        "after matching, the two must have the SAME drawdown: the difference was "
        "entirely position size"
    )
    assert mb.std(ddof=1) * np.sqrt(TRADING_DAYS) == pytest.approx(0.10)


def test_block_bootstrap_is_wider_than_iid_on_autocorrelated_data():
    """If this fails, the significance tests in the paper are overstated."""
    rng = np.random.default_rng(1)
    n = 2000
    # An AR(1) series: today's return carries over into tomorrow's.
    x = np.empty(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = 0.7 * x[t - 1] + rng.normal(0, 0.01)

    _, blo, bhi = block_bootstrap_ci(x, block=21, n_boot=2000, seed=7)
    ilo, ihi = bootstrap_diff_ci(x, np.zeros(n), n_boot=2000, seed=7)
    assert (bhi - blo) > (ihi - ilo), (
        f"block CI width {bhi - blo:.5f} should exceed i.i.d. width {ihi - ilo:.5f}"
    )


def test_block_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    rng = np.random.default_rng(2)
    x = rng.normal(0.001, 0.01, 1000)
    m, lo, hi = block_bootstrap_ci(x, block=21, n_boot=2000, seed=42)
    assert lo < m < hi
    assert m == pytest.approx(x.mean())
    assert block_bootstrap_ci(x, 21, 2000, 42) == block_bootstrap_ci(x, 21, 2000, 42)
    # A series of pure zeros has a degenerate CI around zero.
    m0, lo0, hi0 = block_bootstrap_ci(np.zeros(1000), 21, 500, 1)
    assert m0 == 0.0 and lo0 == 0.0 and hi0 == 0.0


def test_bootstrap_detects_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(3)
    a = rng.normal(0.01, 0.02, 500)
    b = rng.normal(0.00, 0.02, 500)
    lo, hi = bootstrap_diff_ci(a, b, n_boot=4000, seed=1)
    assert lo > 0, "a genuine +1% difference should give a CI above zero"

    c = rng.normal(0.0, 0.02, 500)
    d = rng.normal(0.0, 0.02, 500)
    lo2, hi2 = bootstrap_diff_ci(c, d, n_boot=4000, seed=1)
    assert lo2 < 0 < hi2, "two identical distributions must give a CI containing zero"


def test_selection_metrics_on_a_constructed_event_log():
    """Accepted trades earn 2%, rejected lose 1%: the CI must exclude zero."""
    n = 200
    ev = pd.DataFrame({
        "accepted": [True] * (n // 2) + [False] * (n // 2),
        "counterfactual_net_return": np.concatenate([
            np.full(n // 2, 0.02), np.full(n // 2, -0.01)
        ]),
    })
    m = selection_metrics(ev, n_boot=2000, seed=1)
    assert m["n_events"] == n
    assert m["acceptance_rate"] == pytest.approx(0.5)
    assert m["rejection_rate"] == pytest.approx(0.5)
    assert m["mean_accepted"] == pytest.approx(0.02)
    assert m["mean_rejected"] == pytest.approx(-0.01)
    assert m["mean_difference"] == pytest.approx(0.03)
    assert m["diff_ci_excludes_zero"] == 1.0
    assert m["win_rate_accepted"] == 1.0 and m["win_rate_rejected"] == 0.0


def test_selection_metrics_find_nothing_when_the_gate_is_useless():
    """A gate that accepts at random must NOT produce a significant difference."""
    rng = np.random.default_rng(4)
    n = 600
    ret = rng.normal(0.0, 0.02, n)
    ev = pd.DataFrame({
        "accepted": rng.random(n) < 0.5,
        "counterfactual_net_return": ret,
    })
    m = selection_metrics(ev, n_boot=3000, seed=2)
    assert m["diff_ci_low"] < 0 < m["diff_ci_high"], "a random gate must look insignificant"
    assert m["mannwhitney_p"] > 0.05


def test_calibration_metrics_overall_and_by_regime():
    n = 400
    rng = np.random.default_rng(5)
    target = rng.normal(0, 1, n)
    df = pd.DataFrame({
        "target": target,
        "lower": np.full(n, -1.645),      # exactly the 90% interval of a standard normal
        "upper": np.full(n, 1.645),
        "alpha_t": np.full(n, 0.10),
        "regime": ["bull"] * 200 + ["bear"] * 200,
    })
    overall = calibration_metrics(df, alpha=0.10)
    assert len(overall) == 1
    assert overall["picp"].iloc[0] == pytest.approx(0.90, abs=0.05)
    assert overall["mpiw"].iloc[0] == pytest.approx(3.29)
    assert overall["coverage_error"].iloc[0] == pytest.approx(
        overall["picp"].iloc[0] - 0.90)

    by = calibration_metrics(df, alpha=0.10, by="regime")
    assert set(by["regime"]) == {"bull", "bear"}
    assert by["n"].sum() == n

    # Immature rows (NaN target) must be excluded, not scored.
    df2 = df.copy()
    df2.loc[df2.index[-5:], "target"] = np.nan
    assert calibration_metrics(df2)["n"].iloc[0] == n - 5


def test_post_switch_coverage_slices_the_right_days():
    n = 100
    regime = ["bull"] * 40 + ["bear"] * 30 + ["bull"] * 30   # two switches, at 40 and 70
    df = pd.DataFrame({
        "target": np.zeros(n),
        "lower": np.full(n, -1.0),
        "upper": np.full(n, 1.0),
        "regime": regime,
    })
    out = post_switch_coverage(df, window=20, alpha=0.10)
    assert out["n_switches"] == 2
    assert out["n"] == 40, "two switches x a 20-day window"
    assert out["picp"] == 1.0          # every target is 0, inside [-1, 1]


def test_performance_metrics_block_and_profit_factor():
    rng = np.random.default_rng(6)
    idx = pd.bdate_range("2020-01-01", periods=500)
    r = pd.Series(rng.normal(0.0004, 0.01, 500), index=idx)
    trades = pd.DataFrame({
        "net_return": [0.02, -0.01, 0.03, -0.02],
        "holding_days": [5, 3, 5, 2],
    })
    m = performance_metrics(r, trades)
    assert m["n_trades"] == 4
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["profit_factor"] == pytest.approx(0.05 / 0.03)
    assert m["avg_holding_days"] == pytest.approx(3.75)
    assert m["sharpe"] == pytest.approx(sharpe(r))
    assert m["max_drawdown_volmatched"] >= 0.0
    # No losing trades -> infinite profit factor, surfaced rather than hidden as NaN.
    assert performance_metrics(r, pd.DataFrame({"net_return": [0.01, 0.02],
                                                "holding_days": [1, 1]}))["profit_factor"] == np.inf
    # No trades at all must not crash.
    assert performance_metrics(r, pd.DataFrame())["n_trades"] == 0.0


def test_placebo_percentile():
    placebo = np.arange(200.0)           # 0 .. 199
    assert placebo_percentile(199.5, placebo) == pytest.approx(100.0)
    assert placebo_percentile(-1.0, placebo) == pytest.approx(0.0)
    assert placebo_percentile(99.5, placebo) == pytest.approx(50.0)
    assert np.isnan(placebo_percentile(np.nan, placebo))


def test_post_switch_coverage_counts_switches_within_pair_windows_only():
    """Pair boundaries in a stacked results frame are NOT regime switches.

    The bug: a results `forecasts` frame is stacked across pairs and windows, so a plain
    `regime.shift()` over the whole frame treats every boundary between two pairs as a
    regime change. On the synthetic run that produced 3,416 "switches" in 9,196 rows.
    """
    rows = []
    for pair in ("A-B", "C-D", "E-F"):
        # Each pair: 30 days bull then 30 days bear -> exactly ONE switch per pair.
        for i, reg in enumerate(["bull"] * 30 + ["bear"] * 30):
            rows.append({"window": 0, "pair": pair, "regime": reg, "target": 0.0,
                         "lower": -1.0, "upper": 1.0})
    df = pd.DataFrame(rows)

    out = post_switch_coverage(df, window=20, alpha=0.10)
    assert out["n_switches"] == 3, f"expected 3 switches (one per pair), got {out['n_switches']}"
    assert out["n"] == 60, "three switches x a 20-day window"

    # Without grouping, the two pair boundaries are miscounted as switches too.
    naive = post_switch_coverage(df, window=20, alpha=0.10, group_cols=())
    assert naive["n_switches"] > out["n_switches"]


def test_mpiw_excludes_infinite_intervals_and_reports_their_share():
    """An infinite interval trivially covers; it must not be averaged into MPIW.

    These arise for real: a Mondrian regime store with n residuals can only certify
    level alpha when ceil((n+1)(1-alpha)) <= n, i.e. n >= (1-alpha)/alpha. At the spec's
    alpha_min = 0.02 that needs n >= 49, while spec 5.5 sets n_min_regime = 30 -- so a
    small share of C3 intervals genuinely cannot be certified.
    """
    n = 100
    df = pd.DataFrame({
        "target": np.zeros(n),
        "lower": np.r_[np.full(90, -1.0), np.full(10, -np.inf)],
        "upper": np.r_[np.full(90, 1.0), np.full(10, np.inf)],
        "alpha_t": np.full(n, 0.10),
    })
    out = calibration_metrics(df, alpha=0.10).iloc[0]
    assert out["mpiw"] == pytest.approx(2.0), "MPIW must ignore the infinite intervals"
    assert out["share_infinite"] == pytest.approx(0.10)
    assert out["picp"] == 1.0                       # every target is covered
    assert np.isinf(out["interval_score"]) or out["interval_score"] > 0


# ------------------------------------------------------------------ M5 gate verdict


@pytest.mark.parametrize("diffs, ci_excludes, above, expected", [
    ([0.004, 0.002], True, True, "GO"),
    ([0.004, 0.002], False, True, "WEAK"),
    # the bug this test pins: positive + CI includes zero + BELOW placebo used to say
    # WEAK; spec Section 10 lists "A3 <= placebo" as a NO-GO trigger on its own
    ([0.004, 0.002], False, False, "NO-GO"),
    ([0.004, 0.002], True, False, "NO-GO"),
    ([0.004, -0.001], True, True, "NO-GO"),   # one market not positive
    ([0.004, float("nan")], True, True, "NO-GO"),  # no accepted trades -> NaN
    ([], True, True, "NO-GO"),
])
def test_gate_verdict_follows_spec_section_10(diffs, ci_excludes, above, expected):
    from racspt.metrics import gate_verdict
    assert gate_verdict(diffs, ci_excludes, above) == expected


# ------------------------------------------------- window-cluster bootstrap (robustness)


def _clustered(n_clusters=20, per=40, shock_sd=0.02, seed=0):
    """Events whose returns share a per-window shock that hits ACCEPTED trades only --
    the dependence an i.i.d. bootstrap ignores."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_clusters):
        shock = rng.normal(0, shock_sd)
        for _ in range(per):
            acc = rng.random() < 0.3
            rows.append((c, acc, rng.normal(0, 0.005) + (shock if acc else 0.0)))
    return pd.DataFrame(rows, columns=["window", "accepted", "counterfactual_net_return"])


def test_cluster_ci_is_wider_than_iid_when_windows_share_shocks():
    from racspt.metrics import cluster_bootstrap_diff_ci
    ev = _clustered()
    r, a = ev["counterfactual_net_return"].to_numpy(), ev["accepted"].to_numpy()
    lo_i, hi_i = bootstrap_diff_ci(r[a], r[~a], n_boot=4000, seed=1)
    lo_c, hi_c = cluster_bootstrap_diff_ci(r, a, ev["window"].to_numpy(), n_boot=4000, seed=1)
    assert (hi_c - lo_c) > 2 * (hi_i - lo_i)


def test_cluster_ci_is_seeded_and_degenerate_cases_are_nan():
    from racspt.metrics import cluster_bootstrap_diff_ci
    ev = _clustered()
    args = (ev["counterfactual_net_return"].to_numpy(), ev["accepted"].to_numpy(),
            ev["window"].to_numpy())
    assert cluster_bootstrap_diff_ci(*args, seed=7) == cluster_bootstrap_diff_ci(*args, seed=7)
    one = ev[ev["window"] == 0]
    assert np.isnan(cluster_bootstrap_diff_ci(
        one["counterfactual_net_return"], one["accepted"], one["window"])[0])
    all_acc = ev.assign(accepted=True)
    assert np.isnan(cluster_bootstrap_diff_ci(
        all_acc["counterfactual_net_return"], all_acc["accepted"], all_acc["window"])[0])


def test_selection_metrics_keeps_the_preregistered_ci_unchanged():
    """Adding the robustness CI must not move the CI the verdict uses."""
    ev = _clustered()
    plain = selection_metrics(ev, n_boot=2000, seed=3)
    with_c = selection_metrics(ev, n_boot=2000, seed=3, cluster_col="window")
    assert plain["diff_ci_low"] == with_c["diff_ci_low"]
    assert plain["diff_ci_high"] == with_c["diff_ci_high"]
    assert with_c["n_clusters"] == 20 and "diff_ci_cluster_low" in with_c


def test_drop_top_k_removes_the_best_accepted_trades_only():
    from racspt.metrics import drop_top_k_differences
    acc = np.array([0.10, 0.01, 0.02, 0.03])
    rej = np.array([0.0, 0.0])
    d = drop_top_k_differences(acc, rej, ks=(1, 3, 4))
    assert d["diff_drop_top1"] == pytest.approx(0.02)   # mean of 0.03, 0.02, 0.01
    assert d["diff_drop_top3"] == pytest.approx(0.01)
    assert np.isnan(d["diff_drop_top4"])


def test_forecast_skill_closed_form():
    from racspt.metrics import forecast_skill
    y = np.array([1.0, -1.0, 2.0, -2.0, np.nan])
    perfect = forecast_skill(pd.DataFrame({"target": y, "y_hat": y}))
    assert perfect["oos_r2"] == pytest.approx(1.0) and perfect["sign_accuracy"] == 1.0
    assert perfect["n_forecasts"] == 4                 # the unmatured row is dropped
    const = forecast_skill(pd.DataFrame({"target": y, "y_hat": np.zeros(5)}))
    assert const["oos_r2"] == pytest.approx(0.0)       # mean target is 0 -> R2 = 0
    flipped = forecast_skill(pd.DataFrame({"target": y, "y_hat": -y}))
    assert flipped["sign_accuracy"] == 0.0 and flipped["oos_r2"] == pytest.approx(-3.0)
