"""M3 acceptance tests for conformal.py (spec Section 10, M3).

The spec requires five:
  1. quantile: n=9, alpha=0.1 -> the maximum residual; n=99, alpha=0.1 -> the 90th
     smallest; k > n -> infinity;
  2. i.i.d. Gaussian regression, 5000 test points: C1 coverage within 0.90 +- 0.02;
  3. synthetic noise whose variance doubles halfway: C2's long-run coverage is closer to
     0.90 than C1's;
  4. maturity: the residual from the forecast at t is not in the calibration set before
     t + h;
  5. no look-ahead: changing all prices after day t leaves Y_hat, L, U at days <= t
     unchanged.

Tests 4 and 5 for the full pipeline live in test_forecast.py, which has the model; the
versions here test the conformal state machine in isolation.
"""

import numpy as np
import pytest

from racspt.conformal import (
    ConformalState,
    MaturityQueue,
    PendingForecast,
    covered,
    finite_sample_conformal_quantile,
    interval_score,
)

# --------------------------------------------------------------------------- test 1


def test_quantile_n9_alpha10_is_the_maximum():
    """n=9, alpha=0.1: k = ceil(10 * 0.9) = 9 = n, so the largest residual."""
    r = np.arange(1.0, 10.0)                       # 1 .. 9
    assert finite_sample_conformal_quantile(r, 0.10) == 9.0


def test_quantile_n99_alpha10_is_the_90th_smallest():
    """n=99, alpha=0.1: k = ceil(100 * 0.9) = 90."""
    r = np.arange(1.0, 100.0)                      # 1 .. 99, so the 90th smallest is 90
    assert finite_sample_conformal_quantile(r, 0.10) == 90.0


def test_quantile_is_infinite_when_k_exceeds_n():
    """n=9, alpha=0.05: k = ceil(10 * 0.95) = 10 > 9 -> cannot certify -> inf."""
    assert finite_sample_conformal_quantile(np.arange(1.0, 10.0), 0.05) == np.inf
    assert finite_sample_conformal_quantile([], 0.10) == np.inf
    assert finite_sample_conformal_quantile([np.nan, np.inf], 0.10) == np.inf


def test_quantile_ignores_order_and_nans():
    rng = np.random.default_rng(0)
    r = np.arange(1.0, 100.0)
    shuffled = rng.permutation(r)
    assert finite_sample_conformal_quantile(shuffled, 0.10) == 90.0
    with_nan = np.concatenate([r, [np.nan, np.nan]])
    assert finite_sample_conformal_quantile(with_nan, 0.10) == 90.0


# --------------------------------------------------------------------------- test 2


def test_split_conformal_covers_at_nominal_on_iid_gaussian():
    """C1 on an exchangeable problem: coverage must be 0.90 +- 0.02 over 5000 points."""
    rng = np.random.default_rng(42)
    n_cal, n_test, sigma = 1000, 5000, 1.0

    # A deliberately useless "model": y_hat = 0, so residuals are |y| ~ half-normal.
    # Conformal validity does not depend on the model being good, which is the point.
    cal = np.abs(sigma * rng.standard_normal(n_cal))
    state = ConformalState(alpha_nominal=0.10, cal_window=n_cal, mode="split")
    state.seed(cal)

    q, _, _ = state.quantile()
    y_test = sigma * rng.standard_normal(n_test)
    picp = float(np.mean(np.abs(y_test) <= q))
    assert 0.88 <= picp <= 0.92, f"PICP {picp:.4f} outside 0.90 +- 0.02"


# --------------------------------------------------------------------------- test 3


def _run_variance_shift(mode: str, seed: int = 7, n: int = 4000) -> float:
    """Stream i.i.d. noise whose sigma doubles at the halfway point; return PICP.

    Feedback is immediate here (h = 1) because this test is about the ACI update, not
    about maturity; test 4 covers the delay.
    """
    rng = np.random.default_rng(seed)
    sigma = np.where(np.arange(n) < n // 2, 1.0, 2.0)
    y = sigma * rng.standard_normal(n)

    state = ConformalState(alpha_nominal=0.10, cal_window=250, gamma=0.01, mode=mode)
    state.seed(np.abs(rng.standard_normal(250)))       # warm start from the calm regime

    hits = []
    for t in range(n):
        lo, hi, _, _, _ = state.predict_interval(0.0)
        ok = covered(y[t], lo, hi)
        hits.append(ok)
        state.observe(y_true=y[t], y_hat=0.0, covered=ok)
    # Judge the post-shift stretch, where adaptivity is supposed to matter.
    return float(np.mean(hits[n // 2 :]))


def test_aci_tracks_coverage_better_than_split_after_a_variance_shift():
    picp_split = _run_variance_shift("split")
    picp_aci = _run_variance_shift("aci")
    err_split = abs(picp_split - 0.90)
    err_aci = abs(picp_aci - 0.90)
    assert err_aci < err_split, (
        f"ACI should track 0.90 better: split PICP={picp_split:.4f} (err {err_split:.4f}) "
        f"vs ACI PICP={picp_aci:.4f} (err {err_aci:.4f})"
    )


def test_aci_alpha_moves_and_stays_inside_its_clip_bounds():
    rng = np.random.default_rng(1)
    state = ConformalState(alpha_nominal=0.10, cal_window=100, gamma=0.05,
                           alpha_min=0.02, alpha_max=0.40, mode="aci")
    state.seed(np.abs(rng.standard_normal(100)))
    start = state.alpha_now()
    for _ in range(300):                      # a long run of misses
        state.observe(y_true=99.0, y_hat=0.0, covered=False)
        assert 0.02 <= state.alpha_now() <= 0.40
    assert state.alpha_now() < start, "repeated misses must lower alpha (widen intervals)"
    for _ in range(600):                      # then a long run of hits
        state.observe(y_true=0.0, y_hat=0.0, covered=True)
        assert 0.02 <= state.alpha_now() <= 0.40
    assert state.alpha_now() == pytest.approx(0.40), "sustained hits should hit the cap"


def test_split_never_adapts():
    state = ConformalState(alpha_nominal=0.10, cal_window=50, mode="split")
    state.seed(np.abs(np.random.default_rng(0).standard_normal(50)))
    for _ in range(100):
        state.observe(y_true=99.0, y_hat=0.0, covered=False)
    assert state.alpha_now() == 0.10


# --------------------------------------------------------------------------- test 4


def test_a_residual_is_not_usable_before_its_target_matures():
    """The maturity rule, stated as the spec's own worked example (h = 5).

    A forecast issued at row t must not influence any interval issued before row t + h.
    """
    h = 5
    q = MaturityQueue()
    state = ConformalState(alpha_nominal=0.10, cal_window=126, mode="aci")
    state.seed([1.0] * 126)                    # a flat calibration set we can watch

    for t in range(0, 20):
        # Release only what has matured, exactly as the walk-forward driver does.
        for pf in q.pop_matured(t):
            assert pf.origin_pos <= t - h, (
                f"forecast from row {pf.origin_pos} released at row {t}, "
                f"but it only matures at {pf.mature_pos}"
            )
            state.observe(y_true=50.0, y_hat=0.0, covered=False, regime=pf.regime)
        q.push(PendingForecast(origin_pos=t, mature_pos=t + h, y_hat=0.0,
                               lower=-1.0, upper=1.0, regime=None))

    # A huge residual (50.0) was only ever added for origins <= 20 - h = 15, i.e. 15 of
    # them (origins 0..14 released at rows 5..19).
    assert state.n_updates == 15


def test_maturity_queue_releases_in_order_and_only_once():
    q = MaturityQueue()
    for t in range(10):
        q.push(PendingForecast(t, t + 5, 0.0, -1.0, 1.0, None))
    assert q.pop_matured(4) == []                 # nothing matured yet
    first = q.pop_matured(5)
    assert [p.origin_pos for p in first] == [0]
    assert [p.origin_pos for p in q.pop_matured(7)] == [1, 2]
    assert len(q) == 7
    assert q.pop_matured(7) == []                 # already released, never twice


# --------------------------------------------------------------------------- C3 (M6)


def test_regime_conditional_falls_back_to_pooled_below_the_minimum():
    state = ConformalState(alpha_nominal=0.10, cal_window=126, mode="regime_aci",
                           n_min_regime=30)
    # 100 bull residuals, 5 bear ones.
    state.seed([1.0] * 100, ["bull"] * 100)
    state.seed([9.0] * 5, ["bear"] * 5)

    q_bull, grp_bull, fb_bull = state.quantile("bull")
    assert grp_bull == "bull" and not fb_bull

    q_bear, grp_bear, fb_bear = state.quantile("bear")
    assert fb_bear is True, "5 < 30 residuals must trigger the pooled fallback"
    assert grp_bear == "__pooled__"
    assert state.n_fallbacks == 1 and state.fallback_log[-1][1] == 5


def test_regime_alphas_are_updated_independently():
    state = ConformalState(alpha_nominal=0.10, cal_window=126, gamma=0.05,
                           mode="regime_aci", n_min_regime=1)
    state.seed([1.0] * 40, ["bull"] * 40)
    state.seed([1.0] * 40, ["bear"] * 40)
    for _ in range(50):
        state.observe(y_true=99.0, y_hat=0.0, covered=False, regime="bear")
    assert state.alpha_now("bear") < state.alpha_now("bull")
    assert state.alpha_now("bull") == pytest.approx(0.10)


# --------------------------------------------------------------------------- scoring


def test_interval_score_penalises_misses_and_width():
    # A hit: score is just the width.
    assert interval_score(0.0, -1.0, 1.0, 0.10) == pytest.approx(2.0)
    # A miss by 1.0 above: width + (2/alpha) * 1.0 = 2 + 20.
    assert interval_score(2.0, -1.0, 1.0, 0.10) == pytest.approx(22.0)
    # An infinite interval scores infinitely badly, so PICP cannot be gamed.
    assert interval_score(0.0, -np.inf, np.inf, 0.10) == np.inf
    # Narrow and correct beats wide and correct.
    assert interval_score(0.0, -0.5, 0.5, 0.10) < interval_score(0.0, -5.0, 5.0, 0.10)


def test_covered_is_a_closed_interval():
    assert covered(1.0, -1.0, 1.0) and covered(-1.0, -1.0, 1.0)
    assert not covered(1.0001, -1.0, 1.0)
