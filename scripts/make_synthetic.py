#!/usr/bin/env python
"""M1: generate the offline synthetic universe (spec M1).

Contents: 6 planted cointegrated pairs with Ornstein-Uhlenbeck (mean-reverting) spreads,
6 independent "noise" stocks, and an index whose volatility switches regime twice —
about 3,000 business days.

Why this file exists: every acceptance test from M2 onward needs *ground truth*. On real
prices nobody knows which pairs are genuinely cointegrated, so "did pair selection work?"
is unanswerable. Here the answer is known by construction: the planted pairs must be
selected and the noise pairs must not (M2 test 1), and the index's two planted volatility
regimes must be recovered by the filtered HMM labels with >= 80% accuracy (M6 test 2).

Generative model
----------------
For planted pair k, with ``a`` the log price of leg A and ``b`` the log price of leg B:

    b_t = b_{t-1} + mu_k + sigma_k * eps_t            (leg B: a random walk with drift)
    s_t = phi_k * s_{t-1} + eta_t                      (the spread: AR(1) = discrete OU)
    a_t = alpha_k + beta_k * b_t + s_t                 (leg A is tied to leg B by the spread)

``s`` is stationary when |phi| < 1, so ``a - beta*b`` is stationary while ``a`` and ``b``
are each I(1): that is precisely the definition of cointegration that Engle-Granger
tests for. The half-life of the spread is ``-ln 2 / ln phi``, which is the number M2's
half-life test checks against.

Noise stocks are plain independent random walks, so no pair among them is cointegrated
and any pair containing one should fail the test.

Data structures: all generation happens in NumPy ``float64`` arrays (contiguous memory,
vectorised RNG draws), and only the finished panel becomes a DataFrame — a DataFrame is
the right *interchange* format but the wrong thing to write into cell by cell.
The RNG is ``numpy.random.default_rng(seed)`` (the modern Generator, not the legacy
global ``np.random.seed``) so this script's randomness is independent of any other
component's, and the seed comes from the config (spec rule 4).

Usage:
    python scripts/make_synthetic.py --config configs/synthetic.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.data import describe_panel, save_panel  # noqa: E402

# Per-pair truth. A tuple of tuples (immutable) so a caller cannot edit the ground truth
# that the tests compare against. Half-lives span the spec's accepted 2..60-day band.
#              phi    beta   sigma_eta  mu_b      sigma_b
PAIR_TRUTH: Tuple[Tuple[float, float, float, float, float], ...] = (
    (0.85, 1.00, 0.010, 0.00030, 0.012),   # HL  4.3 d
    (0.90, 0.80, 0.012, 0.00020, 0.014),   # HL  6.6 d
    (0.93, 1.20, 0.010, 0.00025, 0.011),   # HL  9.6 d
    (0.95, 0.60, 0.008, 0.00015, 0.013),   # HL 13.5 d
    (0.97, 1.50, 0.009, 0.00035, 0.010),   # HL 22.8 d
    (0.98, 0.90, 0.007, 0.00010, 0.012),   # HL 34.3 d
)


def half_life(phi: float) -> float:
    """Discrete AR(1) half-life, ``-ln 2 / ln phi`` (the M2 test's ground truth)."""
    return float(-np.log(2.0) / np.log(phi))


def make_panel(
    n_days: int, seed: int, start: str
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, Dict[str, object]]:
    """Build the price panel, the index, the true regime labels and a truth dict.

    Returns the regime labels separately because they are *hidden* state: they must not
    be written into the price CSV the backtest reads, or a later module could
    accidentally train on them. The M6 test loads them from their own file.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)

    columns: Dict[str, np.ndarray] = {}
    truth_pairs: List[Dict[str, float]] = []

    for k, (phi, beta, sig_eta, mu_b, sig_b) in enumerate(PAIR_TRUTH, start=1):
        # Leg B: random walk with drift, in log space. cumsum is the discrete integral
        # of the increments, which is what makes the series I(1).
        rb = mu_b + sig_b * rng.standard_normal(n_days)
        b = np.log(100.0) + np.cumsum(rb)

        # Spread: AR(1). Written as an explicit loop because each value depends on the
        # previous one; this recursion has no vectorised NumPy form (it is a scan).
        # Start at the stationary standard deviation so there is no burn-in transient.
        s = np.empty(n_days, dtype="float64")
        s[0] = rng.standard_normal() * sig_eta / np.sqrt(1.0 - phi**2)
        eta = sig_eta * rng.standard_normal(n_days)
        for t in range(1, n_days):
            s[t] = phi * s[t - 1] + eta[t]

        alpha = np.log(100.0) * (1.0 - beta)   # keeps both legs near 100 at t=0
        a = alpha + beta * b + s

        columns[f"P{k}A"] = np.exp(a)
        columns[f"P{k}B"] = np.exp(b)
        truth_pairs.append(
            {"pair": f"P{k}A-P{k}B", "phi": phi, "beta": beta,
             "half_life": half_life(phi), "alpha": alpha}
        )

    # Noise stocks: independent random walks, pairwise non-cointegrated.
    for k in range(1, 7):
        r = 0.0002 + 0.013 * rng.standard_normal(n_days)
        columns[f"N{k}"] = np.exp(np.log(100.0) + np.cumsum(r))

    panel = pd.DataFrame(columns, index=dates).astype("float64")
    panel.index.name = "Date"

    # ---- Index with two volatility switches -------------------------------------
    # Three segments: calm -> turbulent (with negative drift) -> calm. The HMM should
    # separate them mostly by volatility, which is exactly the caveat the spec tells us
    # to report (5.6, "states often separate by volatility more than by direction").
    bounds = (0, int(0.40 * n_days), int(0.60 * n_days), n_days)
    seg_params = ((0.0004, 0.008), (-0.0010, 0.028), (0.0005, 0.009))  # (mu, sigma)
    idx_ret = np.empty(n_days, dtype="float64")
    labels = np.empty(n_days, dtype="int8")
    for seg, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        mu, sig = seg_params[seg]
        idx_ret[lo:hi] = mu + sig * rng.standard_normal(hi - lo)
        labels[lo:hi] = seg
    index = pd.Series(np.exp(np.log(10000.0) + np.cumsum(idx_ret)), index=dates,
                      name="SYN_INDEX", dtype="float64")
    regimes = pd.Series(labels, index=dates, name="true_regime")

    truth = {
        "pairs": truth_pairs,
        "noise": [f"N{k}" for k in range(1, 7)],
        "regime_segments": [
            {"segment": s, "start": str(dates[lo].date()), "end": str(dates[hi - 1].date()),
             "mu": seg_params[s][0], "sigma": seg_params[s][1]}
            for s, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:]))
        ],
        "n_days": n_days,
        "seed": seed,
    }
    return panel, index, regimes, truth


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--n-days", type=int, default=3000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    panel, index, regimes, truth = make_panel(args.n_days, cfg.seed, cfg.data.start)

    sha_panel = save_panel(panel, cfg.data.cache)
    sha_index = save_panel(index.to_frame(), cfg.data.index_cache)
    truth_path = Path(cfg.data.cache).with_name("synthetic_truth.json")
    regime_path = Path(cfg.data.cache).with_name("synthetic_true_regimes.csv")
    import json
    truth_path.write_text(json.dumps(truth, indent=2), encoding="utf-8")
    regimes.to_frame().to_csv(regime_path, date_format="%Y-%m-%d")

    print(describe_panel(panel, "synthetic panel"))
    print(describe_panel(index.to_frame(), "synthetic index"))
    print(f"\nplanted pairs (phi -> half-life, the M2 ground truth):")
    for p in truth["pairs"]:
        print(f"  {p['pair']:<10s} phi={p['phi']:.2f}  beta={p['beta']:.2f}  "
              f"HL={p['half_life']:.2f} d")
    print(f"\nnoise stocks : {', '.join(truth['noise'])}")
    print("regime segments:")
    for s in truth["regime_segments"]:
        print(f"  seg {s['segment']}: {s['start']} .. {s['end']}  "
              f"mu={s['mu']:+.4f}  sigma={s['sigma']:.3f}")
    print(f"\nwrote {cfg.data.cache}         sha256={sha_panel}")
    print(f"wrote {cfg.data.index_cache}   sha256={sha_index}")
    print(f"wrote {truth_path}")
    print(f"wrote {regime_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
