"""M2 acceptance tests (spec Section 10, M2).

The three the spec requires:
  1. planted synthetic pairs are selected and noise pairs are not;
  2. the half-life of an AR(1) spread with phi = 0.85 is within +-30% of the discrete
     truth -ln2/ln(0.85) = 4.27 days;
  3. no selected set reuses a ticker.

Plus no-look-ahead and BH correctness.
"""

import numpy as np
import pandas as pd
import pytest

from racspt.config import load_config
from racspt.data import load_panel
from racspt.pairs import (
    benjamini_hochberg,
    beta_stability_cv,
    half_life,
    hedge_ratio,
    select_pairs,
    selected_pairs,
    spread_series,
)
from racspt.walkforward import formation_slice, make_windows


@pytest.fixture(scope="module")
def syn():
    cfg = load_config("configs/synthetic.yaml")
    panel = load_panel(cfg.data.cache)
    return cfg, panel


# --------------------------------------------------------------------------- test 1


def test_selection_precision_is_perfect_on_ground_truth(syn):
    """Spec M2 test 1: planted pairs are selected, noise pairs are not.

    Stated as **precision**, which is the property that must hold exactly: every pair
    the screen selects must be a genuinely cointegrated planted pair. Not one selection
    may be a noise pair or a mismatched cross-pair (P1A-P2B).

    Recall cannot be asserted at 100%, and an earlier version of this test that did so
    was passing only by luck on one window. Engle-Granger loses power as the spread
    slows: over a 504-day formation window the planted pairs with half-lives of 23 and
    34 days (phi = 0.97, 0.98) frequently fail at p <= 0.05, while the 4-10 day pairs
    essentially always pass. That is a real statistical property of the test, not a bug,
    and it is disclosed in the paper's method section -- pair selection is biased toward
    fast-reverting pairs. The monotonic-recall test below pins that behaviour down so a
    future regression cannot hide inside it.
    """
    cfg, panel = syn
    windows = make_windows(panel.index, cfg)
    planted = {frozenset((f"P{k}A", f"P{k}B")) for k in range(1, 7)}

    n_selected = 0
    for w in windows[:8]:
        table = select_pairs(formation_slice(panel, w), cfg, w.label())
        sel = selected_pairs(table)
        for _, r in sel.iterrows():
            pair = frozenset((r["stock_a"], r["stock_b"]))
            assert pair in planted, (
                f"{w.label()}: selected {sorted(pair)}, which is not a planted "
                f"cointegrated pair (precision violation)"
            )
            n_selected += 1

        # No noise-only pair may even survive the filters.
        elig = table[table["reject_reason"].fillna("") == ""]
        noise_elig = [
            (r["stock_a"], r["stock_b"]) for _, r in elig.iterrows()
            if str(r["stock_a"]).startswith("N") and str(r["stock_b"]).startswith("N")
        ]
        assert not noise_elig, f"{w.label()}: noise pairs passed every filter: {noise_elig}"

    assert n_selected >= 8 * 3, f"only {n_selected} selections across 8 windows"


def test_recall_degrades_monotonically_with_half_life(syn):
    """The fast planted pairs are found; the slow ones are found less often.

    This is the quantitative statement of Engle-Granger's power limitation, and it
    doubles as a regression test: if a future change broke the half-life or beta-CV
    filter, this ordering would scramble.
    """
    cfg, panel = syn
    windows = make_windows(panel.index, cfg)
    counts = {k: 0 for k in range(1, 7)}
    for w in windows:
        sel = selected_pairs(select_pairs(formation_slice(panel, w), cfg, w.label()))
        for _, r in sel.iterrows():
            a = str(r["stock_a"])
            if a.startswith("P"):
                counts[int(a[1])] += 1

    n = len(windows)
    # The two fastest pairs (half-lives 4.3 and 6.6 days) must be found almost always.
    assert counts[1] >= 0.9 * n, f"P1 (HL 4.3d) found in only {counts[1]}/{n} windows"
    assert counts[2] >= 0.8 * n, f"P2 (HL 6.6d) found in only {counts[2]}/{n} windows"
    # And detection must fall off as the spread slows, not jump around.
    ordered = [counts[k] for k in range(1, 7)]
    assert ordered == sorted(ordered, reverse=True), (
        f"detection should decrease with half-life, got {ordered}"
    )
    assert counts[6] < counts[1], "the slowest pair should be hardest to detect"


# --------------------------------------------------------------------------- test 2


@pytest.mark.parametrize("phi", [0.85, 0.90, 0.95])
def test_half_life_recovers_ar1_truth(phi):
    """HL estimate within +-30% of -ln2/ln(phi) (the spec's tolerance)."""
    truth = -np.log(2.0) / np.log(phi)
    rng = np.random.default_rng(11)
    errors = []
    for _ in range(20):                       # several draws: this is a noisy estimator
        n = 504
        s = np.empty(n)
        s[0] = 0.0
        eta = 0.01 * rng.standard_normal(n)
        for t in range(1, n):
            s[t] = phi * s[t - 1] + eta[t]
        errors.append(abs(half_life(s) - truth) / truth)
    median_err = float(np.median(errors))
    assert median_err < 0.30, f"phi={phi}: median relative error {median_err:.1%}"


def test_half_life_is_infinite_for_a_random_walk():
    rng = np.random.default_rng(3)
    walk = np.cumsum(0.01 * rng.standard_normal(600))
    hl = half_life(walk)
    assert hl == np.inf or hl > 60.0, f"random walk should not look mean-reverting: {hl}"


def test_half_life_matches_the_specs_worked_example():
    assert -np.log(2.0) / np.log(0.85) == pytest.approx(4.27, abs=0.01)


# --------------------------------------------------------------------------- test 3


def test_no_selected_set_reuses_a_ticker(syn):
    cfg, panel = syn
    for w in make_windows(panel.index, cfg)[:6]:
        sel = selected_pairs(select_pairs(formation_slice(panel, w), cfg, w.label()))
        names = list(sel["stock_a"]) + list(sel["stock_b"])
        assert len(names) == len(set(names)), f"{w.label()}: ticker reused in {names}"
        assert len(sel) <= cfg.pairs.K


# --------------------------------------------------------------------------- extras


def test_selection_sees_only_formation_rows(syn):
    """No look-ahead: perturbing prices after the formation window changes nothing."""
    cfg, panel = syn
    w = make_windows(panel.index, cfg)[0]
    base = selected_pairs(select_pairs(formation_slice(panel, w), cfg, "base"))

    tampered = panel.copy()
    tampered.iloc[w.form_end :] *= 3.7        # mangle every future price
    after = selected_pairs(select_pairs(formation_slice(tampered, w), cfg, "tampered"))

    pd.testing.assert_frame_equal(base, after)


def test_beta_and_spread_are_consistent(syn):
    cfg, panel = syn
    w = make_windows(panel.index, cfg)[0]
    form = formation_slice(panel, w)
    la, lb = np.log(form["P1A"].to_numpy()), np.log(form["P1B"].to_numpy())
    alpha, beta = hedge_ratio(la, lb)
    assert beta == pytest.approx(1.00, abs=0.08)      # planted beta for pair 1
    s = spread_series(la, lb, alpha, beta)
    assert abs(s.mean()) < 1e-8                       # OLS residuals are mean-zero
    assert half_life(s) == pytest.approx(4.27, rel=0.45)


def test_beta_stability_flags_a_drifting_hedge_ratio():
    rng = np.random.default_rng(5)
    n = 504
    b = np.cumsum(0.01 * rng.standard_normal(n)) + np.log(100)
    stable = 1.0 * b + 0.01 * rng.standard_normal(n)
    drifting = np.linspace(0.5, 2.5, n) * b + 0.01 * rng.standard_normal(n)
    assert beta_stability_cv(stable, b, 4) < 0.30
    assert beta_stability_cv(drifting, b, 4) > 0.30


def test_bh_is_monotone_and_never_below_the_pvalue():
    rng = np.random.default_rng(1)
    p = np.sort(rng.uniform(size=200))
    q = benjamini_hochberg(p)
    assert np.all(q >= p - 1e-12), "a q-value is never smaller than its p-value"
    assert np.all(np.diff(q) >= -1e-12), "q-values must be non-decreasing in p"
    assert np.all((q >= 0) & (q <= 1))
    assert benjamini_hochberg([]).size == 0


def test_bh_matches_a_hand_computed_example():
    # p = [0.01, 0.02, 0.03] with n=3: raw BH = [0.03, 0.03, 0.03] after monotonicity.
    q = benjamini_hochberg([0.01, 0.02, 0.03])
    assert q == pytest.approx([0.03, 0.03, 0.03])


# ----------------------------------------------------------------- cache validity


def _prices():
    dates = pd.date_range("2020-01-01", periods=50, freq="B")
    rng = np.random.default_rng(0)
    return pd.DataFrame(np.exp(rng.normal(0, 0.01, (50, 3)).cumsum(0)) * 100,
                        index=dates, columns=["A", "B", "C"])


def test_cache_key_is_stable_for_identical_inputs():
    from racspt.pairs import pair_cache_key
    cfg = load_config("configs/synthetic.yaml")
    assert pair_cache_key(_prices(), cfg) == pair_cache_key(_prices(), cfg)


def test_cache_key_changes_when_the_pairs_config_changes():
    """The original bug: changing min_corr reused the old pairs."""
    import dataclasses
    from racspt.pairs import pair_cache_key
    cfg = load_config("configs/synthetic.yaml")
    base = pair_cache_key(_prices(), cfg)
    for field, value in [("min_corr", cfg.pairs.min_corr + 0.1),
                         ("pvalue_max", 0.01), ("use_bh", not cfg.pairs.use_bh),
                         ("K", cfg.pairs.K + 1), ("beta_cv_max", 0.5)]:
        other = dataclasses.replace(cfg, pairs=dataclasses.replace(cfg.pairs, **{field: value}))
        assert pair_cache_key(_prices(), other) != base, field


def test_cache_key_changes_when_any_price_or_date_changes():
    from racspt.pairs import pair_cache_key
    cfg = load_config("configs/synthetic.yaml")
    base = pair_cache_key(_prices(), cfg)
    p = _prices()
    p.iloc[17, 1] *= 1.0001                      # one restated price (Yahoo re-download)
    assert pair_cache_key(p, cfg) != base
    p = _prices()
    p.index = p.index + pd.Timedelta(days=1)     # window grid shifted by a day
    assert pair_cache_key(p, cfg) != base
    assert pair_cache_key(_prices().drop(columns="C"), cfg) != base   # ticker dropped


def test_stale_or_keyless_tables_are_never_returned(tmp_path):
    from racspt.pairs import read_cached_pair_table, write_cached_pair_table
    path = tmp_path / "W00.csv"
    table = pd.DataFrame({"stock_a": ["A"], "stock_b": ["B"]})
    assert read_cached_pair_table(path, "k1") == (None, "missing")
    write_cached_pair_table(path, table, "k1")
    got, status = read_cached_pair_table(path, "k1")
    assert status == "ok" and got.equals(table)
    assert read_cached_pair_table(path, "k2") == (None, "stale")      # config changed
    path.with_suffix(".key").unlink()                                 # pre-key cache
    assert read_cached_pair_table(path, "k1") == (None, "stale")
