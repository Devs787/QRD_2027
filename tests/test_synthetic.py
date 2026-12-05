"""The synthetic universe must actually contain what the later tests assume.

These are ground-truth checks on the generator itself: if the planted spreads are not
stationary and the noise walks are not I(1), every M2/M6 acceptance test built on them
is meaningless.
"""

import numpy as np
import pytest
from statsmodels.tsa.stattools import adfuller, coint

from scripts_import import make_synthetic  # noqa: F401  (see conftest)


def test_half_life_formula_matches_the_spec_example():
    """Spec M2 states -ln2/ln(0.85) = 4.27 days."""
    assert make_synthetic.half_life(0.85) == pytest.approx(4.27, abs=0.01)


def test_planted_pairs_are_cointegrated_and_noise_is_not():
    panel, index, regimes, truth = make_synthetic.make_panel(
        n_days=1500, seed=7, start="2014-01-01"
    )
    log = np.log(panel)

    for p in truth["pairs"]:
        a, b = p["pair"].split("-")
        pval = coint(log[a], log[b])[1]
        assert pval < 0.01, f"{p['pair']} should be strongly cointegrated, got p={pval:.3f}"

    # Noise pairs: a handful, to keep the test fast. None should pass at 5%.
    noise_pvals = [coint(log["N1"], log[c])[1] for c in ("N2", "N3", "N4", "N5", "N6")]
    assert sum(p < 0.05 for p in noise_pvals) <= 1, (
        f"noise pairs look cointegrated: {noise_pvals}"
    )


def test_planted_spread_is_stationary_with_the_right_beta():
    panel, _, _, truth = make_synthetic.make_panel(n_days=1500, seed=7, start="2014-01-01")
    log = np.log(panel)
    for p in truth["pairs"][:3]:
        a, b = p["pair"].split("-")
        spread = log[a] - p["beta"] * log[b] - p["alpha"]
        assert adfuller(spread, autolag="AIC", result_object=False)[1] < 0.01


def test_index_regimes_have_separated_volatility():
    _, index, regimes, truth = make_synthetic.make_panel(
        n_days=1500, seed=7, start="2014-01-01"
    )
    r = np.log(index).diff().dropna()
    lab = regimes.reindex(r.index)
    vols = r.groupby(lab).std()
    assert vols.loc[1] > 2.0 * vols.loc[0], "the turbulent segment must be clearly higher vol"
    assert len(regimes.unique()) == 3


def test_regimes_are_not_leaked_into_the_price_panel():
    panel, _, regimes, _ = make_synthetic.make_panel(900, seed=1, start="2014-01-01")
    assert "true_regime" not in panel.columns
    assert not any("regime" in c.lower() for c in panel.columns)
