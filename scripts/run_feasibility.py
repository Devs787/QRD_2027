#!/usr/bin/env python
"""M7b: the feasibility condition for conformal selective trading.

Reads each market's `events.csv` (gate-ruled A3 events), decomposes the acceptance
barrier tau into its conformal-width and cost parts, computes the R^2 a forecaster
would need to clear it, and compares that with the R^2 actually attainable (measured
in M4). Writes a table to results/feasibility/ and a log-scale figure to
paper/figures/.

Diagnostic only: nothing here feeds a strategy or changes a reported return.

Usage:
    python scripts/run_feasibility.py --markets india us ftse tsx dax asx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from racspt.config import load_config          # noqa: E402
from racspt.feasibility import feasibility_table  # noqa: E402

GATE_STRATEGY = "A3_cp_aci"


def load_events(market: str) -> pd.DataFrame:
    path = ROOT / "results" / market / "events.csv"
    if not path.exists():
        raise SystemExit(f"missing {path} -- run scripts/run_walkforward.py first")
    e = pd.read_csv(path)
    e = e[(e["strategy"] == GATE_STRATEGY) & e["gate_ruled"]]
    if e.empty:
        raise SystemExit(f"{market}: no gate-ruled {GATE_STRATEGY} events")
    return e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", nargs="+",
                    default=["india", "us", "ftse", "tsx", "dax", "asx"])
    ap.add_argument("--r2-attainable", type=float, default=0.0006,
                    help="measured R^2 ceiling at h=5 (M4 diagnostics)")
    ap.add_argument("--r2-best", type=float, default=0.0123,
                    help="best R^2 we ever achieved (india, ols_z+shrink)")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    # The gate uses the DECISION level alpha_gate, not the calibration alpha: the
    # barrier is set by the interval the gate actually reads.
    alphas = set()
    per_market: dict = {}
    for m in args.markets:
        cfg = load_config(ROOT / "configs" / f"{m}.yaml")
        alphas.add(cfg.conformal.alpha_gate)
        e = load_events(m)
        per_market[m] = {
            "half_widths": ((e["gate_upper"] - e["gate_lower"]) / 2.0).to_numpy(),
            "costs": e["cost_buffer"].to_numpy(),
            "accepted": e["accepted"].to_numpy(),
        }

    if len(alphas) != 1:
        raise SystemExit(f"markets disagree on alpha_gate: {sorted(alphas)}")
    alpha = alphas.pop()

    t = feasibility_table(per_market, alpha=alpha, r2_attainable=args.r2_attainable)

    pd.set_option("display.width", 250)
    from racspt.feasibility import half_width_multiplier
    z = half_width_multiplier(alpha)
    print("=" * 100)
    print(f"FEASIBILITY CONDITION   alpha_gate = {alpha}   z = {z:.4f}")
    print("=" * 100)
    show = t[["market", "n_events", "sigma_e", "half_width", "cost", "tau",
              "cost_share", "r2_req_k2", "r2_req_k3", "shortfall_k3",
              "p_accept_predicted", "p_accept_observed"]]
    print(show.round(6).to_string(index=False))

    print(f"\nattainable R^2 at h=5 (ceiling, M4) : {args.r2_attainable}")
    print(f"best R^2 we ever achieved            : {args.r2_best}")
    print(f"mean required R^2 (kappa=3)          : {t.r2_req_k3.mean():.4f}")
    print(f"shortfall vs ceiling   (kappa=3)     : {t.shortfall_k3.mean():.0f}x")
    print(f"shortfall vs our best  (kappa=3)     : "
          f"{(t.r2_req_k3 / args.r2_best).mean():.0f}x")
    print(f"\ncost share of the barrier            : "
          f"{t.cost_share.min():.3f} to {t.cost_share.max():.3f}  "
          f"(the conformal width is the rest)")
    print("predicted acceptance from skill alone : "
          f"{t.p_accept_predicted.max():.3e}   observed: "
          f"{t.p_accept_observed.min():.4f} to {t.p_accept_observed.max():.4f}")
    print("\n-> observed acceptance exceeds the skill-driven prediction by many orders")
    print("   of magnitude, so acceptance is NOT driven by forecast skill. It tracks")
    print("   interval width, i.e. volatility. The gate is a volatility filter.")

    out = ROOT / "results" / "feasibility"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "feasibility.csv", index=False)
    print(f"\nwrote {out / 'feasibility.csv'}")

    if not args.no_figure:
        make_figure(t, args.r2_attainable, args.r2_best)


def make_figure(t: pd.DataFrame, r2_attainable: float, r2_best: float) -> None:
    """Required vs attainable skill, log scale. The whole argument in one panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = np.arange(len(t))
    w = 0.38

    ax.bar(x - w / 2, t.r2_req_k3, w, label=r"required $R^2$ ($\kappa=3$)",
           color="#4C78A8", edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, t.r2_req_k2, w, label=r"required $R^2$ ($\kappa=2$)",
           color="#9ECAE1", edgecolor="black", linewidth=0.5)

    ax.axhline(r2_attainable, color="#D62728", linestyle="--", linewidth=1.6,
               label=rf"attainable ceiling at $h=5$ ({r2_attainable})")
    ax.axhline(r2_best, color="#E8A33D", linestyle=":", linewidth=1.6,
               label=rf"best achieved ({r2_best})")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(t.market)
    ax.set_ylabel(r"$R^2$ (log scale)")
    ax.set_title("Forecast skill required by the conformal gate vs skill attainable")
    # Headroom above the bars so the legend never sits on top of them.
    ax.set_ylim(r2_attainable / 2.5, float(t.r2_req_k2.max()) * 12.0)
    ax.legend(fontsize=8, loc="upper center", ncol=2, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, which="both")

    # Label the gap in the empty band between the ceiling and the bars.
    mid = float(np.sqrt(t.r2_req_k3.min() * r2_attainable))
    ax.annotate(f"{(t.r2_req_k3.mean() / r2_attainable):.0f}x",
                xy=(-0.46, mid), fontsize=11, ha="left", va="center",
                color="#D62728", weight="bold")
    ax.annotate("", xy=(-0.30, t.r2_req_k3.min()), xytext=(-0.30, r2_attainable),
                arrowprops=dict(arrowstyle="<->", color="#D62728", lw=1.3))

    fig.tight_layout()
    dest = ROOT / "paper" / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(dest / f"fig_feasibility.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {dest / 'fig_feasibility.png'} (+ .pdf)")


if __name__ == "__main__":
    main()
