#!/usr/bin/env python
"""RQ1/RQ3 diagnostic: why does C2 (ACI) cover less than its nominal level?

Read-only: uses each market's saved results/<market>/forecasts.csv; changes nothing.
Findings and methodology are written up in paper/c2_coverage_investigation.md.

Usage:
    python scripts/c2_coverage.py --markets india us
    python scripts/c2_coverage.py --markets india us > results/diagnostics/c2_coverage.txt

Six checks: (1) recompute coverage, (2) by window, (3) by regime, (4) do alpha updates
follow the ACI rule, (5) calibration-set size, (6) coverage CI with dependence. Plus
diagnostics for the cause: coverage by day-in-window, C1-vs-C2 gap, alpha at bounds,
and the theoretical ACI guarantee for a 126-step run.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from racspt.config import load_config  # noqa: E402

pd.set_option("display.width", 140)
# Reporting bins for "position in the trading window" (days since the window opened).
# A display choice, not a model setting: they only group rows for printing.
DAY_BINS = [-1, 4, 24, 49, 74, 99, 10_000]
DAY_LABELS = ["0-4", "5-24", "25-49", "50-74", "75-99", "100+"]


def load(mk, h):
    fc = pd.read_csv(f"results/{mk}/forecasts.csv", parse_dates=["date"])
    fc = fc.dropna(subset=["target"]).copy()                 # matured only
    fc["cov_recomputed"] = (fc["lower"] <= fc["target"]) & (fc["target"] <= fc["upper"])
    fc["covered"] = fc["covered"].astype(bool)
    fc = fc.sort_values(["mode", "pair", "window", "date"])
    fc["day"] = fc.groupby(["mode", "pair", "window"]).cumcount()   # 0 = first trading day
    return fc


def cluster_ci(df, n_boot, seed, col="covered"):
    """95% CI of mean coverage, resampling whole pair-windows (forecasts overlap: h=5)."""
    g = df.groupby(["pair", "window"])[col].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    m = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return np.quantile(m, [0.025, 0.975])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+", default=["india", "us"])
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    for mk in args.markets:
        cfg = load_config(f"configs/{mk}.yaml")
        c = cfg.conformal
        H, ALPHA = cfg.features.horizon, c.alpha
        fc = load(mk, H)
        c1, c2, c3 = (fc[fc["mode"] == m] for m in ("split", "aci", "regime_aci"))
        print(f"\n{'=' * 78}\n{mk.upper()}   gamma={c.gamma} cal_window={c.cal_window} "
              f"alpha={c.alpha} clip=[{c.alpha_min}, {c.alpha_max}]\n{'=' * 78}")

        # 1 -------------------------------------------------------------------------
        print("[1] coverage recomputed from (lower, upper, target)")
        for name, d in [("C1", c1), ("C2", c2), ("C3", c3)]:
            mism = int((d["covered"] != d["cov_recomputed"]).sum())
            print(f"    {name}: stored {d['covered'].mean():.4f}  recomputed "
                  f"{d['cov_recomputed'].mean():.4f}  mismatches {mism}  n={len(d)}")

        # 6 -------------------------------------------------------------------------
        print("[6] coverage 95% CI (resampling pair-windows, since 5-day targets overlap)")
        for name, d in [("C1", c1), ("C2", c2), ("C3", c3)]:
            lo, hi = cluster_ci(d, args.n_boot, cfg.seed)
            print(f"    {name}: {d['covered'].mean():.4f}  CI [{lo:.4f}, {hi:.4f}]  "
                  f"{'nominal inside' if lo <= 1 - ALPHA <= hi else 'nominal OUTSIDE'}")

        # 2 -------------------------------------------------------------------------
        print("[2] by window: C1 vs C2 coverage")
        w = pd.DataFrame({"C1": c1.groupby("window")["covered"].mean(),
                          "C2": c2.groupby("window")["covered"].mean()})
        w["C2-C1"] = w["C2"] - w["C1"]
        print(f"    C2 below nominal in {int((w['C2'] < 1 - ALPHA).sum())}/{len(w)} windows; "
              f"C2 >= C1 in {int((w['C2-C1'] >= 0).sum())}/{len(w)}")
        print(f"    worst 3 C2 windows: " + ", ".join(
            f"W{i:02d} {v:.3f}" for i, v in w["C2"].nsmallest(3).items()))
        print(f"    C2 window coverage: mean {w['C2'].mean():.4f}, sd {w['C2'].std():.4f}")

        # 3 -------------------------------------------------------------------------
        print("[3] by regime (filtered label at forecast origin)")
        r = pd.DataFrame({"n": c2.groupby("regime").size(),
                          "C1": c1.groupby("regime")["covered"].mean(),
                          "C2": c2.groupby("regime")["covered"].mean(),
                          "C3": c3.groupby("regime")["covered"].mean()})
        print("    " + r.round(4).to_string().replace("\n", "\n    "))

        # 4 -------------------------------------------------------------------------
        print("[4] ACI alpha updates")
        d = c2.copy()
        # Within a pair-window, alpha_t moves only when a forecast made h days earlier
        # matures. Expected step = gamma * (alpha - err_{t-h}), then clip.
        d["err_lag"] = (~d.groupby(["pair", "window"])["covered"].shift(H).astype("boolean")
                        ).astype("float")
        d["a_next"] = d.groupby(["pair", "window"])["alpha_t"].shift(-1)
        d["err_for_next"] = d.groupby(["pair", "window"])["err_lag"].shift(-1)
        ok = d.dropna(subset=["a_next", "err_for_next"])
        pred = np.clip(ok["alpha_t"] + c.gamma * (ALPHA - ok["err_for_next"]), c.alpha_min, c.alpha_max)
        match = np.isclose(pred, ok["a_next"], atol=1e-12)
        print(f"    steps matching alpha_t+1 = clip(alpha_t + gamma*(alpha - err_t-h)): "
              f"{match.mean() * 100:.2f}% of {len(ok)}")
        miss_steps = ok[ok["err_for_next"] == 1]
        print(f"    after a matured MISS alpha went down in "
              f"{(miss_steps['a_next'] < miss_steps['alpha_t']).mean() * 100:.1f}% "
              f"(the rest are at the alpha_min clip)")
        print(f"    alpha_t: mean {d['alpha_t'].mean():.4f}, min {d['alpha_t'].min():.3f}, "
              f"max {d['alpha_t'].max():.3f}; at alpha_min {(d['alpha_t'] <= c.alpha_min + 1e-12).mean() * 100:.2f}%, "
              f"at alpha_max {(d['alpha_t'] >= c.alpha_max - 1e-12).mean() * 100:.2f}%")

        # 5 -------------------------------------------------------------------------
        print("[5] calibration set")
        print(f"    cal_n: min {int(c2['cal_n'].min())}, max {int(c2['cal_n'].max())} "
              f"(cal_window {c.cal_window}); infinite intervals "
              f"{np.isinf(c2['upper']).mean() * 100:.2f}%")

        # cause diagnostics ---------------------------------------------------------
        print("[cause] coverage by position in the 126-day window")
        bins = pd.cut(c2["day"], DAY_BINS, labels=DAY_LABELS)
        b = pd.DataFrame({"C1": c1.groupby(pd.cut(c1["day"], DAY_BINS,
                           labels=DAY_LABELS))["covered"].mean(),
                          "C2": c2.groupby(bins)["covered"].mean(),
                          "C2 mean alpha": c2.groupby(bins)["alpha_t"].mean()})
        print("    " + b.round(4).to_string().replace("\n", "\n    "))
        # miss rate in the calibration block vs in trading: is the error scale drifting?
        T = c2.groupby(["pair", "window"]).size().median()
        bound = (max(ALPHA, 1 - ALPHA) + c.gamma) / (c.gamma * T)
        print(f"[theory] ACI guarantee (Gibbs & Candes 2021): |miss rate - alpha| <= "
              f"(max(a,1-a)+gamma)/(gamma*T) = {bound:.2f} for T={int(T)} steps per run")
        miss = 1 - c2["covered"].mean()
        print(f"         -> no useful guarantee inside one pair-window. With the observed miss "
              f"rate {miss:.3f}, the expected drift is gamma*(alpha-miss) = "
              f"{c.gamma * (ALPHA - miss):+.5f}/step, i.e. {c.gamma * (ALPHA - miss) * T:+.4f} "
              f"over a whole window")
        # error-scale shift: realised 90% quantile of |e| in trading vs the q issued on day 0
        e = c1.assign(abs_e=(c1["target"] - c1["y_hat"]).abs())
        pw = e.groupby(["pair", "window"]).agg(q0=("q", "first"),
                                               realised=("abs_e", lambda x: x.quantile(1 - ALPHA)))
        ratio = pw["realised"] / pw["q0"]
        print(f"[shift] realised {1 - ALPHA:.0%} |error| in trading / calibration q on day 0: median "
              f"{ratio.median():.3f}; > 1 in {(ratio > 1).mean() * 100:.0f}% of "
              f"{len(ratio)} pair-windows (1.0 = calibration block representative)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
