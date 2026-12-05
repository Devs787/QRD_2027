"""M6 acceptance tests (spec Section 10, M6).

The four the spec requires:
  1. **filtered, no look-ahead:** changing index data after t leaves g_t unchanged;
  2. on synthetic data with two planted volatility regimes, filtered labels recover them
     with >= 80% accuracy after state naming;
  3. C3 falls back to pooled residuals when a regime has fewer than n_min_regime, and
     logs it;
  4. state means and volatilities are printed for each window.

Test 1 is the one that matters. hmmlearn's `model.predict()` runs Viterbi over the whole
sequence, so it would let tomorrow's crash relabel today -- the forward filter here must
provably not do that.
"""

import numpy as np
import pandas as pd
import pytest

from racspt.config import load_config
from racspt.conformal import ConformalState
from racspt.data import load_market, load_panel
from racspt.regime import (
    REGIME_NAMES,
    build_observations,
    filtered_labels,
    fit_regime_model,
    forward_filter,
    regime_labels_for_window,
)
from racspt.walkforward import make_windows


@pytest.fixture(scope="module")
def syn():
    cfg = load_config("configs/synthetic.yaml")
    index = load_panel(cfg.data.index_cache).iloc[:, 0]
    truth = pd.read_csv("data/raw/synthetic_true_regimes.csv",
                        index_col=0, parse_dates=True)["true_regime"]
    panel = load_panel(cfg.data.cache)
    return cfg, index, truth, panel


# --------------------------------------------------------------------------- test 1


def test_filtered_labels_do_not_change_when_the_future_changes(syn):
    """The no-look-ahead guarantee, stated as a test.

    Fit once, then filter twice: on the full series, and on a series whose values after
    day t have been replaced with a violent crash. Every label at or before t must be
    bit-identical.
    """
    cfg, index, _, panel = syn
    windows = make_windows(panel.index, cfg)
    w = windows[3]
    form_dates = panel.index[w.form_start : w.form_end]
    fitted = fit_regime_model(index, cfg, form_dates)

    cut = index.index[w.trade_start + 20]

    clean = filtered_labels(index, fitted, cfg)
    tampered_index = index.copy()
    after = tampered_index.index > cut
    # A violent, regime-changing shock strictly after the cut.
    tampered_index.loc[after] = tampered_index.loc[after] * np.linspace(
        1.0, 0.3, int(after.sum())
    )
    tampered = filtered_labels(tampered_index, fitted, cfg)

    a = clean.loc[:cut]
    b = tampered.loc[:cut]
    assert len(a) > 100
    assert list(a) == list(b), "a label at or before t changed when the FUTURE changed"

    # The tamper must actually have changed something later, or this proves nothing.
    assert list(clean.loc[cut:]) != list(tampered.loc[cut:]), "perturbation had no effect"


def test_truncating_the_future_leaves_past_labels_identical(syn):
    """Equivalent check by truncation rather than perturbation."""
    cfg, index, _, panel = syn
    w = make_windows(panel.index, cfg)[3]
    fitted = fit_regime_model(index, cfg, panel.index[w.form_start : w.form_end])
    cut = index.index[w.trade_start + 30]
    full = filtered_labels(index, fitted, cfg)
    short = filtered_labels(index, fitted, cfg, upto=cut)
    assert list(full.loc[:cut]) == list(short.loc[:cut])


def test_filtered_labels_differ_from_viterbi(syn):
    """Positive proof that we are not secretly running Viterbi.

    Viterbi (`model.predict()`) maximises over the WHOLE sequence, so it smooths away
    short excursions that a causal filter must show. If our labels matched it exactly,
    that would be evidence we had used the future. They must agree broadly (both describe
    the same market) while differing on a meaningful minority of days.
    """
    cfg, index, _, panel = syn
    w = make_windows(panel.index, cfg)[6]
    fitted = fit_regime_model(index, cfg, panel.index[w.form_start : w.form_end])

    from racspt.regime import build_observations

    obs, dates = build_observations(index, cfg.regime.vol_window)
    z = fitted.standardise(obs)
    viterbi = [fitted.names[int(s)] for s in fitted.model.predict(z)]
    ours = list(filtered_labels(index, fitted, cfg))

    assert len(ours) == len(viterbi)
    disagree = float(np.mean([a != b for a, b in zip(ours, viterbi)]))
    assert disagree > 0.005, (
        f"filtered labels agree with Viterbi on {100 * (1 - disagree):.2f}% of days -- "
        f"suspiciously close; are we using the future?"
    )
    assert disagree < 0.60, f"filtered and Viterbi disagree on {disagree:.1%} of days"


# --------------------------------------------------------------------------- test 2


def test_planted_volatility_regimes_are_recovered(syn):
    """>= 80% accuracy against the planted segments, after state naming.

    The synthetic index has three segments: calm, turbulent (with negative drift), calm.
    Accuracy is measured as "does the filtered label separate turbulent from calm", which
    is what the two-state truth actually encodes -- the planted middle segment is both
    the volatile one and the falling one.
    """
    cfg, index, truth, panel = syn
    w = make_windows(panel.index, cfg)[6]
    fitted = fit_regime_model(index, cfg, panel.index[w.form_start : w.form_end])
    labels = filtered_labels(index, fitted, cfg)

    joined = pd.DataFrame({"pred": labels, "true": truth.reindex(labels.index)}).dropna()
    # Planted segment 1 is the turbulent/falling one; 0 and 2 are calm.
    is_turbulent = joined["true"] == 1
    flagged = joined["pred"] == "bear"
    acc = float((is_turbulent == flagged).mean())
    assert acc >= 0.80, f"recovered the planted regimes with only {acc:.1%} accuracy"


def test_state_names_are_ordered_by_mean_return(syn):
    cfg, index, _, panel = syn
    w = make_windows(panel.index, cfg)[6]
    fitted = fit_regime_model(index, cfg, panel.index[w.form_start : w.form_end])
    stats = fitted.state_stats.sort_values("mean_daily_return")
    assert list(stats["name"]) == list(REGIME_NAMES), (
        f"state naming is not ordered by mean return: {stats[['name', 'mean_daily_return']]}"
    )
    assert set(fitted.names.values()) == set(REGIME_NAMES)


# --------------------------------------------------------------------------- test 3


def test_c3_falls_back_to_pooled_and_logs_it():
    state = ConformalState(alpha_nominal=0.10, cal_window=126, mode="regime_aci",
                           n_min_regime=30)
    state.seed([1.0] * 80, ["bull"] * 80)
    state.seed([5.0] * 7, ["bear"] * 7)

    q_bull, grp, fb = state.quantile("bull")
    assert grp == "bull" and not fb

    q_bear, grp, fb = state.quantile("bear")
    assert fb is True and grp == "__pooled__"
    assert state.n_fallbacks == 1
    assert state.fallback_log[-1] == ("bear", 7), "the fallback must log the shortfall"

    # Once the regime has enough residuals of its own, it stops borrowing.
    state.seed([5.0] * 30, ["bear"] * 30)
    _, grp, fb = state.quantile("bear")
    assert grp == "bear" and not fb


def test_c3_keeps_separate_alphas_per_regime():
    state = ConformalState(alpha_nominal=0.10, cal_window=126, gamma=0.05,
                           mode="regime_aci", n_min_regime=1)
    state.seed([1.0] * 50, ["bull"] * 50)
    state.seed([1.0] * 50, ["bear"] * 50)
    for _ in range(40):
        state.observe(y_true=99.0, y_hat=0.0, covered=False, regime="bear")
    assert state.alpha_now("bear") < state.alpha_now("bull")
    assert state.alpha_now("bull") == pytest.approx(0.10)


# --------------------------------------------------------------------------- test 4


def test_state_statistics_are_reported_per_window(syn):
    """Spec 5.6 asks for state means and volatilities per window, for the paper."""
    cfg, index, _, panel = syn
    for w in make_windows(panel.index, cfg)[:3]:
        labels, stats = regime_labels_for_window(index, cfg, w, panel.index)
        assert len(stats) == cfg.regime.n_states
        for col in ("state", "name", "mean_daily_return", "ann_return",
                    "realised_vol_ann", "persistence"):
            assert col in stats.columns
        assert stats["realised_vol_ann"].between(0.0, 5.0).all()
        assert stats["persistence"].between(0.0, 1.0).all()
        # Labels must cover the whole window, formation and trading.
        assert labels.index[-1] >= w.trade_end_date - pd.Timedelta(days=7)
        assert set(labels.unique()) <= set(REGIME_NAMES)


# --------------------------------------------------------------------- forward filter


def test_forward_filter_matches_a_hand_computed_two_state_example():
    """One step of the recursion, worked by hand.

    Two states, identical emissions, so the posterior after step 1 is driven purely by
    startprob and the transition matrix.
    """
    startprob = np.array([0.7, 0.3])
    transmat = np.array([[0.9, 0.1], [0.2, 0.8]])
    means = np.array([[0.0], [0.0]])
    variances = np.array([[1.0], [1.0]])
    obs = np.zeros((2, 1))

    post = forward_filter(obs, startprob, transmat, means, variances)
    np.testing.assert_allclose(post[0], [0.7, 0.3], atol=1e-12)
    # step 2: p(g) = sum_g' p(g') A[g', g]  -> [0.7*0.9 + 0.3*0.2, 0.7*0.1 + 0.3*0.8]
    np.testing.assert_allclose(post[1], [0.69, 0.31], atol=1e-12)
    np.testing.assert_allclose(post.sum(axis=1), 1.0)


def test_forward_filter_does_not_underflow_over_a_long_series():
    """Log-space arithmetic: a naive product would reach exactly 0 within a few hundred steps."""
    rng = np.random.default_rng(0)
    n = 3000
    obs = rng.normal(0, 1, (n, 2))
    post = forward_filter(obs, np.array([0.5, 0.5]), np.array([[0.95, 0.05], [0.05, 0.95]]),
                          np.array([[0.0, 0.0], [1.0, 1.0]]), np.ones((2, 2)))
    assert np.all(np.isfinite(post))
    np.testing.assert_allclose(post.sum(axis=1), 1.0, atol=1e-10)


def test_observations_are_return_and_log_volatility(syn):
    cfg, index, _, _ = syn
    obs, dates = build_observations(index, cfg.regime.vol_window)
    assert obs.shape[1] == 2
    assert np.all(np.isfinite(obs))
    assert len(dates) == len(obs)
    # The first vol_window rows cannot have a full volatility window.
    assert dates[0] > index.index[cfg.regime.vol_window - 1]


def test_sticky_prior_produces_persistent_regimes(syn):
    """Regimes must last weeks, not days (see configs/*.yaml for the measurement)."""
    import dataclasses

    cfg, index, _, panel = syn
    w = make_windows(panel.index, cfg)[6]
    form = panel.index[w.form_start : w.form_end]

    sticky = fit_regime_model(index, cfg, form)
    assert np.mean(np.diag(sticky.model.transmat_)) > 0.90, (
        "the sticky prior should give strongly self-transitioning states"
    )
    labels = filtered_labels(index, sticky, cfg, upto=panel.index[w.trade_end - 1])
    trading = labels.loc[panel.index[w.trade_start]:]
    switch_rate = float((trading != trading.shift()).iloc[1:].mean())
    assert switch_rate < 0.15, f"labels still switch on {switch_rate:.1%} of days"

    # And setting the prior to 0 reproduces the spec's unstable behaviour, so the
    # RQ4 sensitivity arm is actually testing something different.
    plain_cfg = dataclasses.replace(
        cfg, regime=dataclasses.replace(cfg.regime, sticky_prior=0.0))
    plain = fit_regime_model(index, plain_cfg, form)
    assert np.mean(np.diag(plain.model.transmat_)) < np.mean(np.diag(sticky.model.transmat_))
