"""M3 tests at the pipeline level: features + forecaster + conformal together.

These cover the two acceptance checks that cannot be tested on the conformal state alone:
  * test 4 (maturity) end to end -- a residual only enters calibration h days later;
  * test 5 (no look-ahead) -- changing every price after day t leaves y_hat, L and U at
    days <= t bit-for-bit unchanged.

The no-look-ahead test is the single most valuable test in the repo: it is the one that
would catch a leak introduced by any future edit to features.py, forecast.py or
conformal.py, which is exactly the class of bug that silently inflates results.
"""

import numpy as np
import pandas as pd
import pytest

from racspt.config import load_config
from racspt.data import load_panel
from racspt.features import FEATURE_COLUMNS, MAX_LOOKBACK, build_pair_frame
from racspt.forecast import fit_pair_model, make_train_split
from racspt.pairs import hedge_ratio
from racspt.walkforward import (
    build_window_frame,
    make_windows,
    pair_window_positions,
    run_pair_conformal,
)


@pytest.fixture(scope="module")
def setup():
    cfg = load_config("configs/synthetic.yaml")
    panel = load_panel(cfg.data.cache)
    index = load_panel(cfg.data.index_cache).iloc[:, 0]
    windows = make_windows(panel.index, cfg)
    return cfg, panel, index, windows


def _frame_for(cfg, panel, index, w, a="P1A", b="P1B"):
    """Build one pair's frame spanning formation + trading, with warm-up history.

    alpha and beta are estimated on formation rows only, exactly as pair selection does.
    The window boundary is resolved by date inside run_pair_conformal, never by a count.
    """
    la = np.log(panel[a].to_numpy()[w.form_start : w.form_end])
    lb = np.log(panel[b].to_numpy()[w.form_start : w.form_end])
    alpha, beta = hedge_ratio(la, lb)
    frame = build_window_frame(panel, index, w, a, b, alpha, beta, cfg)
    return frame, alpha, beta


def test_frame_has_every_feature_and_no_nans(setup):
    cfg, panel, index, windows = setup
    frame, _, _ = _frame_for(cfg, panel, index, windows[0])
    form_lo, form_hi, _, _ = pair_window_positions(frame, windows[0])
    n_form = form_hi - form_lo
    for col in FEATURE_COLUMNS:
        assert col in frame.columns, f"missing feature {col}"
        assert frame[col].notna().all(), f"{col} has NaNs after the warm-up drop"
    # The last h rows cannot have a matured target.
    h = cfg.features.horizon
    assert frame["target"].iloc[-h:].isna().all()
    assert frame["target"].iloc[:-h].notna().all()
    assert n_form >= cfg.windows.trading_days + h + 30


def test_target_is_exactly_the_h_day_spread_change(setup):
    cfg, panel, index, windows = setup
    frame, _, _ = _frame_for(cfg, panel, index, windows[0])
    h = cfg.features.horizon
    s = frame["spread"]
    expected = s.shift(-h) - s
    pd.testing.assert_series_equal(frame["target"], expected, check_names=False)


# --------------------------------------------------------------------------- test 5


def test_no_lookahead_future_prices_cannot_change_past_forecasts(setup):
    """Spec M3 test 5: change every price strictly AFTER day t; nothing at or before t moves.

    Two details this test has to get right, both of which produced a false result first
    time round:

    * The cut must be **strictly after** the day being checked. A forecast issued on
      trading day 2 legitimately uses day-2 prices, so perturbing from day 0 onward and
      then demanding day-2 outputs be unchanged tests the wrong thing.
    * The perturbation must actually move the spread. Scaling *both* legs by a constant
      shifts the spread by ``(1 - beta) * ln(scale)``, which for a planted pair with
      beta ~= 1.0 is almost exactly zero -- the tamper cancels and the test passes
      vacuously. Perturbing one leg (and the index) avoids that.
    """
    cfg, panel, index, windows = setup
    w = windows[1]
    cut_offset = 10                      # t = the 10th trading day of the window
    cut = w.trade_start + cut_offset     # rows > cut are tampered

    frame_a, alpha, beta = _frame_for(cfg, panel, index, w)
    out_a = run_pair_conformal(frame_a, cfg, w, mode="aci", label="clean")

    panel_t = panel.copy()
    panel_t.iloc[cut + 1 :, panel_t.columns.get_loc("P1A")] *= 1.5   # one leg only
    panel_t.iloc[cut + 1 :, panel_t.columns.get_loc("P1B")] *= 0.7
    index_t = index.copy()
    index_t.iloc[cut + 1 :] *= 0.4

    frame_b = build_window_frame(panel_t, index_t, w, "P1A", "P1B", alpha, beta, cfg)
    out_b = run_pair_conformal(frame_b, cfg, w, mode="aci", label="tampered")

    # Sanity: the tamper must actually have changed the future, or this proves nothing.
    assert not np.allclose(out_a["y_hat"].to_numpy()[cut_offset + 1 :],
                           out_b["y_hat"].to_numpy()[cut_offset + 1 :]), (
        "the perturbation had no effect at all -- the test would pass vacuously"
    )

    n_check = cut_offset + 1             # output rows 0..10 inclusive
    for col in ("y_hat", "q", "lower", "upper", "alpha_t", "cal_n", "spread", "zscore"):
        np.testing.assert_allclose(
            out_a[col].to_numpy()[:n_check].astype("float64"),
            out_b[col].to_numpy()[:n_check].astype("float64"),
            rtol=1e-12, atol=0.0,
            err_msg=f"{col} at days <= t changed when prices AFTER t changed",
        )


def test_training_block_never_reaches_past_the_formation_window(setup):
    cfg, panel, index, windows = setup
    w = windows[0]
    frame, _, _ = _frame_for(cfg, panel, index, w)
    form_lo, form_hi, trade_lo, trade_hi = pair_window_positions(frame, w)
    n_form = form_hi - form_lo
    split = make_train_split(n_form, cfg)
    h = cfg.features.horizon

    # The last training row's target matures at train_hi - 1 + h, which must still be
    # inside the formation block (that is what the gap of h rows buys).
    assert split.train_hi - 1 + h < split.cal_lo
    # The calibration block stops h rows short of the end of F, so that the LAST
    # calibration row's target (cal_hi - 1 + h) still matures inside the formation
    # window. The literal "last 126 rows of F" would leak h targets into the trading
    # window; see the forecast.py module docstring.
    assert split.cal_hi == n_form - h
    assert split.cal_hi - 1 + h < n_form
    assert split.n_cal == cfg.windows.trading_days
    assert split.n_train == n_form - cfg.windows.trading_days - 2 * h


# --------------------------------------------------------------------------- test 4


def test_calibration_set_grows_only_as_targets_mature(setup):
    cfg, panel, index, windows = setup
    frame, _, _ = _frame_for(cfg, panel, index, windows[0])
    out = run_pair_conformal(frame, cfg, windows[0], mode="aci", label="t")
    h = cfg.features.horizon
    n_cal = cfg.conformal.cal_window

    # The deque is full from the start (seeded with 126 formation residuals), so the
    # observable signature of the maturity rule is alpha_t: it cannot move until the
    # first trading-window forecast matures, h days in.
    alpha = out["alpha_t"].to_numpy()
    assert np.all(alpha[:h] == alpha[0]), (
        "alpha moved before any trading-window forecast could mature"
    )
    assert out["cal_n"].iloc[0] == n_cal
    # And it must move eventually, or ACI is not actually running (spec red flag).
    assert not np.all(alpha == alpha[0]), "alpha never moved: ACI is not updating"


def test_calibration_residuals_come_from_the_trained_model(setup):
    cfg, panel, index, windows = setup
    frame, _, _ = _frame_for(cfg, panel, index, windows[0])
    form_lo, form_hi, _, _ = pair_window_positions(frame, windows[0])
    fitted = fit_pair_model(frame.iloc[form_lo:form_hi], cfg, label="t")
    assert len(fitted.cal_residuals) == pytest.approx(cfg.windows.trading_days, abs=1)
    assert np.all(fitted.cal_residuals >= 0)
    # Out-of-sample calibration MAE should exceed the in-sample fit quality; if the
    # calibration block were accidentally in-sample this would collapse.
    assert fitted.cal_mae > 0
    assert 0.0 <= fitted.train_r2 <= 1.0


def test_split_and_ridge_both_run(setup):
    import dataclasses

    cfg, panel, index, windows = setup
    frame, _, _ = _frame_for(cfg, panel, index, windows[0])
    for mode in ("split", "aci"):
        out = run_pair_conformal(frame, cfg, windows[0], mode=mode, label=mode)
        assert len(out) > 100
        if mode == "split":
            assert out["alpha_t"].nunique() == 1, "C1 must not adapt alpha"
    cfg_ridge = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, type="ridge"))
    out = run_pair_conformal(frame, cfg_ridge, windows[0], mode="aci", label="ridge")
    assert out["y_hat"].notna().all()


def test_intervals_are_finite_and_contain_the_point_forecast(setup):
    cfg, panel, index, windows = setup
    frame, _, _ = _frame_for(cfg, panel, index, windows[0])
    out = run_pair_conformal(frame, cfg, windows[0], mode="aci")
    assert np.isfinite(out["q"]).all(), "126 seeded residuals should never give q = inf"
    assert (out["lower"] <= out["y_hat"]).all()
    assert (out["y_hat"] <= out["upper"]).all()
    # Empirical coverage on matured rows should be in the right neighbourhood of 0.90.
    cov = out["covered"].dropna()
    assert 0.60 <= cov.mean() <= 1.0, f"coverage {cov.mean():.3f} is implausible"



@pytest.mark.parametrize("cal_window, n_start", [(63, 63), (126, 126), (252, 126)])
def test_cal_window_changes_only_the_rolling_set_not_the_forecaster(setup, cal_window, n_start):
    """RQ4.2 must isolate the calibration window: the model and its point forecasts are
    identical for every cal_window, and the rolling set starts at min(cal_window, block)."""
    import dataclasses
    cfg, panel, index, windows = setup
    frame, _, _ = _frame_for(cfg, panel, index, windows[0])
    base = run_pair_conformal(frame, cfg, windows[0], mode="aci", label="t")
    arm_cfg = dataclasses.replace(
        cfg, conformal=dataclasses.replace(cfg.conformal, cal_window=cal_window))
    arm = run_pair_conformal(frame, arm_cfg, windows[0], mode="aci", label="t")
    np.testing.assert_array_equal(arm["y_hat"].to_numpy(), base["y_hat"].to_numpy())
    assert arm["cal_n"].iloc[0] == n_start
    if cal_window > n_start:          # the set grows once trading residuals mature
        assert arm["cal_n"].iloc[-1] > n_start
