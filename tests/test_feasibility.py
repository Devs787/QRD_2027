"""Tests for the M7b feasibility condition.

The module is a derivation, so the tests check the ALGEBRA against independently
computed values and known limits -- not against our own output.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from racspt.feasibility import (
    acceptance_probability,
    feasibility_table,
    half_width_multiplier,
    required_r2,
    tau_terms,
)


def test_z_multiplier_known_values():
    # alpha = 0.10 two-sided -> 95th percentile of the standard normal.
    assert half_width_multiplier(0.10) == pytest.approx(1.6448536, abs=1e-6)
    assert half_width_multiplier(0.05) == pytest.approx(1.9599640, abs=1e-6)
    # alpha = 1.0 would be a zero-width interval; alpha = 0 an infinite one.
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            half_width_multiplier(bad)


def test_tau_is_z_when_costs_are_zero():
    """With C = 0 the barrier is purely the conformal width, so tau == z exactly.

    This is the cleanest statement of the paper's point: even a frictionless market
    leaves a 1.645-sigma barrier in place.
    """
    q = np.array([0.05, 0.08, 0.02, 0.11])
    t = tau_terms(q, np.zeros_like(q), alpha=0.10)
    assert t.tau == pytest.approx(1.6448536269514722, abs=1e-12)
    assert t.cost_term == pytest.approx(0.0, abs=1e-12)
    assert t.cost_share == pytest.approx(0.0, abs=1e-12)


def test_tau_decomposition_adds_up_by_hand():
    """One event, computed by hand.

    q = 0.06, alpha = 0.10 -> sigma_e = 0.06 / 1.6448536270 = 0.0364774099.
    C = 0.003 -> cost term = 0.003 / 0.0364774099 = 0.0822426813.
    tau = 1.6448536270 + 0.0822426813 = 1.7270963083.
    """
    t = tau_terms(np.array([0.06]), np.array([0.003]), alpha=0.10)
    assert t.sigma_e == pytest.approx(0.0364774099, abs=1e-9)
    assert t.cost_term == pytest.approx(0.0822426813, abs=1e-9)
    assert t.tau == pytest.approx(1.7270963083, abs=1e-9)
    assert t.tau == pytest.approx(t.width_term + t.cost_term, abs=1e-12)


def test_required_r2_limits_and_monotonicity():
    # tau = 0 needs no skill; the bar is at zero.
    assert required_r2(0.0, 3.0) == 0.0
    # tau == kappa means a kappa-sigma forecast sits exactly at the bar: R2 = 1/2.
    assert required_r2(3.0, 3.0) == pytest.approx(0.5)
    # Always a valid R2.
    for tau in (0.1, 1.0, 1.645, 5.0, 50.0):
        for k in (1.0, 2.0, 3.0):
            r = required_r2(tau, k)
            assert 0.0 <= r < 1.0
    # Monotone: harder bar -> more skill needed; rarer forecast -> less skill needed.
    assert required_r2(2.0, 3.0) > required_r2(1.0, 3.0)
    assert required_r2(1.75, 2.0) > required_r2(1.75, 3.0)
    for bad_k in (0.0, -1.0):
        with pytest.raises(ValueError):
            required_r2(1.0, bad_k)


def test_required_r2_inverts_acceptance_geometry():
    """R2_req must be the skill at which a kappa-sigma forecast EXACTLY reaches tau.

    Independent check of eq. 5 by substituting back into eq. 4.
    """
    for tau in (0.8, 1.6448536, 2.5):
        for kappa in (1.5, 2.0, 3.0):
            r2 = required_r2(tau, kappa)
            reach = kappa * np.sqrt(r2) / np.sqrt(1.0 - r2)   # eq. 4
            assert reach == pytest.approx(tau, rel=1e-9)


def test_acceptance_probability_is_zero_without_skill_and_rises_with_it():
    assert acceptance_probability(1.75, 0.0) == 0.0
    # At the skill the formula says is required for a kappa-sigma draw, acceptance is
    # exactly the two-tailed mass beyond kappa.
    for kappa in (2.0, 3.0):
        r2 = required_r2(1.75, kappa)
        assert acceptance_probability(1.75, r2) == pytest.approx(
            2 * norm.sf(kappa), rel=1e-9
        )
    # Monotone in skill.
    probs = [acceptance_probability(1.75, r) for r in (1e-4, 1e-3, 1e-2, 0.1)]
    assert probs == sorted(probs)
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError):
            acceptance_probability(1.75, bad)


def test_attainable_skill_predicts_essentially_no_acceptance():
    """The paper's quantitative claim: at the measured R2 ceiling the gate should
    accept a negligible share of signals, far below what we observe."""
    assert acceptance_probability(1.75, 0.0006) < 1e-10
    # Even our best-ever forecaster is nowhere near the observed 1.7-4.7%.
    assert acceptance_probability(1.75, 0.0123) < 1e-3


def test_feasibility_table_shape_and_mismatch_guard():
    rng = np.random.default_rng(0)
    per_market = {
        "a": {"half_widths": rng.uniform(0.03, 0.09, 50),
              "costs": rng.uniform(0.002, 0.004, 50),
              "accepted": rng.random(50) < 0.03},
        "b": {"half_widths": rng.uniform(0.02, 0.05, 40),
              "costs": rng.uniform(0.002, 0.003, 40),
              "accepted": rng.random(40) < 0.05},
    }
    t = feasibility_table(per_market, alpha=0.10, r2_attainable=0.0006)
    assert list(t.market) == ["a", "b"]
    assert (t.r2_req_k2 > t.r2_req_k3).all()        # 2-sigma bar is harder
    assert (t.tau > 1.6448).all()                   # costs only add
    assert (t.n_events == [50, 40]).all()
    with pytest.raises(ValueError):
        tau_terms(np.array([0.05, 0.06]), np.array([0.003]), alpha=0.10)
    with pytest.raises(ValueError):
        tau_terms(np.array([]), np.array([]), alpha=0.10)
