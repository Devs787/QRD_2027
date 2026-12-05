#!/usr/bin/env python
"""Turn a compare_markets.py run into a readable report: REPORT.md + three PNG charts.

Every number is read from results/compare/<name>/ at run time; nothing is typed in.
Run scripts/compare_markets.py first (and, for the official verdict text,
scripts/selection_gate.py, whose output this script copies in if gate.txt exists).

Usage:
    python scripts/compare_markets.py --markets india us
    python scripts/selection_gate.py --markets india us > results/compare/india_vs_us/gate.txt
    python scripts/make_comparison_report.py --name india_vs_us

Writes results/report/<name>/{REPORT.md, calibration.png, selection.png, sharpe.png}.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Reference categorical palette, slots 1 and 2 in fixed order (dataviz palette.md).
SERIES = ["#257de0", "#f47230"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STRATEGY_LABEL = {
    "A0_zscore": "A0  z-score only", "A1_ml_point": "A1  point forecast",
    "A2_cp_split": "A2  split conformal", "A3_cp_aci": "A3  ACI gate",
    "P_random": "P   random placebo", "A4_cp_aci_sized": "A4  ACI + sizing",
    "A5_racspt": "A5  regime ACI + sizing",
}


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def calibration_chart(cal: pd.DataFrame, markets, target: float, path: Path):
    variants = ["C1_split", "C2_aci", "C3_regime_aci"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    style(ax)
    ax.axvline(target, color=INK2, linewidth=1, linestyle="--")
    ax.text(target, -0.55, f"target {target:.2f} ", color=INK2, fontsize=8, ha="right")
    for i, mk in enumerate(markets):
        sub = cal[cal["market"] == mk].set_index("variant").reindex(variants)
        y = [k + (i - 0.5) * 0.25 for k in range(len(variants))]
        ax.scatter(sub["picp"], y, s=70, color=SERIES[i], edgecolor="white",
                   linewidth=2, zorder=3, label=mk)
        for yy, v in zip(y, sub["picp"]):
            ax.text(v, yy + 0.16, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(variants)), ["C1 split", "C2 ACI", "C3 regime ACI"])
    ax.set_ylim(len(variants) - 0.35, -0.75)
    ax.set_xlabel("Coverage (PICP): share of outcomes inside the interval", color=INK2)
    ax.set_title("Interval coverage vs the 0.90 target", color=INK, loc="left", fontsize=11,
                 pad=22)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def selection_chart(sel: pd.DataFrame, markets, path: Path):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    style(ax)
    ax.axvline(0, color=INK2, linewidth=1)
    for i, mk in enumerate(markets):
        r = sel[sel["market"] == mk].iloc[0]
        d, lo, hi = (r["mean_difference"] * 100, r["diff_ci_low"] * 100,
                     r["diff_ci_high"] * 100)
        ax.plot([lo, hi], [i, i], color=SERIES[i], linewidth=2, solid_capstyle="round")
        if "diff_ci_cluster_low" in r and pd.notna(r["diff_ci_cluster_low"]):
            clo, chi = r["diff_ci_cluster_low"] * 100, r["diff_ci_cluster_high"] * 100
            ax.plot([clo, chi], [i + 0.2, i + 0.2], color=SERIES[i], linewidth=1,
                    linestyle=(0, (3, 2)))
            ax.text(chi, i + 0.2, "  window-cluster CI", va="center", fontsize=7,
                    color=INK2)
        ax.scatter([d], [i], s=80, color=SERIES[i], edgecolor="white", linewidth=2,
                   zorder=3)
        ax.text(d, i - 0.28, f"{d:+.2f}%  [{lo:+.2f}, {hi:+.2f}]", ha="center",
                fontsize=8, color=INK)
    ax.set_yticks(range(len(markets)), markets)
    ax.set_ylim(len(markets) - 0.4, -0.7)
    lo_x, hi_x = ax.get_xlim()
    ax.set_xlim(lo_x, hi_x + 0.2 * (hi_x - lo_x))   # room for the "window-cluster CI" label
    ax.set_xlabel("Accepted minus rejected mean trade return, % (95% bootstrap CI)",
                  color=INK2)
    ax.set_title("Does the ACI gate pick better trades? (CI crossing 0 = not significant)",
                 color=INK, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def sharpe_chart(perf: pd.DataFrame, markets, order, path: Path):
    piv = perf.pivot(index="strategy", columns="market", values="sharpe").reindex(order)
    fig, ax = plt.subplots(figsize=(7, 4))
    style(ax)
    ax.axvline(0, color=INK2, linewidth=1)
    h = 0.36
    for i, mk in enumerate(markets):
        y = [k + (i - 0.5) * (h + 0.04) for k in range(len(order))]
        vals = piv[mk].fillna(0.0)
        ax.barh(y, vals, height=h, color=SERIES[i], label=mk, edgecolor="white",
                linewidth=1)
    ax.set_yticks(range(len(order)), [STRATEGY_LABEL.get(s, s) for s in order])
    ax.invert_yaxis()
    ax.set_xlabel("Annualised Sharpe ratio (no trades = shown as 0)", color=INK2)
    ax.set_title("Sharpe by strategy, common period", color=INK, loc="left", fontsize=11,
                 pad=22)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def git_head() -> str:
    """HEAD hash, with -dirty if tracked files are modified (same rule as run_walkforward)."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=False).stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=False).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def version_table(markets) -> str:
    """One row per market: the code commit, config fingerprint and data checksums that
    produced results/<market>/, read from the files run_walkforward.py wrote there."""
    lines = ["| market | results commit | config sha256 | data sha256 (panel / index) |",
             "|---|---|---|---|"]
    for mk in markets:
        d = Path("results") / mk
        commit = (d / "commit.txt").read_text().strip() if (d / "commit.txt").exists() else "?"
        cfg_sha = (hashlib.sha256((d / "config.yaml").read_bytes()).hexdigest()[:12]
                   if (d / "config.yaml").exists() else "?")
        data = "?"
        if (d / "data_sha.txt").exists():
            data = " / ".join(ln.split()[-1][:12]
                              for ln in (d / "data_sha.txt").read_text().splitlines() if ln)
        lines.append(f"| {mk} | `{commit[:12]}{'-dirty' if commit.endswith('-dirty') else ''}`"
                     f" | `{cfg_sha}` | `{data}` |")
    return "\n".join(lines)


def md_table(df: pd.DataFrame, fmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        # Counts (n_events, trades) are whole numbers stored as floats: print them as ints.
        cells = [str(int(v)) if isinstance(v, float) and v.is_integer() and abs(v) >= 1
                 else fmt.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="folder under results/compare/")
    ap.add_argument("--target", type=float, default=0.90)
    args = ap.parse_args()

    src = Path("results/compare") / args.name
    out = Path("results/report") / args.name
    out.mkdir(parents=True, exist_ok=True)
    perf = pd.read_csv(src / "performance.csv")
    sel = pd.read_csv(src / "selection.csv")
    cal = pd.read_csv(src / "calibration.csv")
    start, end = (src / "period.txt").read_text().split()
    markets = list(sel["market"])
    order = list(dict.fromkeys(perf["strategy"]))

    calibration_chart(cal, markets, args.target, out / "calibration.png")
    selection_chart(sel, markets, out / "selection.png")
    sharpe_chart(perf, markets, order, out / "sharpe.png")

    cal_t = cal.pivot(index="variant", columns="market", values="picp")
    sel_cols = ["n_events", "n_accepted", "mean_accepted", "mean_rejected",
                "mean_difference", "diff_ci_low", "diff_ci_high", "diff_ci_cluster_low",
                "diff_ci_cluster_high", "n_clusters", "mannwhitney_p", "diff_drop_top1",
                "diff_drop_top3", "diff_drop_top5"]
    sel_t = sel.set_index("market")[[c for c in sel_cols if c in sel]].T
    sel_t.index.name = "metric"
    perf_t = perf.pivot(index="strategy", columns="market", values="sharpe").reindex(order)
    trades_t = perf.pivot(index="strategy", columns="market", values="n_trades").reindex(order)
    perf_t.columns = [f"Sharpe {c}" for c in perf_t.columns]
    trades_t.columns = [f"trades {c}" for c in trades_t.columns]
    days = perf.groupby("market")["n_days"].first()

    gate = src / "gate.txt"
    gate_text = gate.read_text() if gate.exists() else ""
    verdict = next((ln.strip() for ln in gate_text.splitlines() if ln.startswith("  >>>")),
                   "(run selection_gate.py into gate.txt to include the official verdict)")

    # Plain-language uncertainty statement, built from the numbers (never typed in).
    notes = []
    for _, r in sel.iterrows():
        mk = r["market"]
        if "diff_ci_cluster_low" in r and pd.notna(r["diff_ci_cluster_low"]):
            if r["diff_ci_cluster_low"] <= 0 <= r["diff_ci_cluster_high"]:
                notes.append(
                    f"* **{mk}:** the window-cluster CI [{r['diff_ci_cluster_low'] * 100:+.2f}%, "
                    f"{r['diff_ci_cluster_high'] * 100:+.2f}%] includes zero, so once trades in "
                    f"the same window are treated as dependent, the data cannot distinguish "
                    f"the gate from no selection at all. The observed "
                    f"{r['mean_difference'] * 100:+.2f}% is a point estimate, not evidence.")
            else:
                notes.append(f"* **{mk}:** the window-cluster CI excludes zero.")
        drops = [(k, r.get(f"diff_drop_top{k}")) for k in (3, 5)]
        flips = [k for k, v in drops if pd.notna(v) and (v <= 0) != (r["mean_difference"] <= 0)]
        if flips:
            notes.append(f"  Removing the best {min(flips)} accepted trades (of "
                         f"{int(r['n_accepted'])}) flips the sign of the difference: the "
                         f"advantage is concentrated in a few winners.")
    uncertainty = "\n".join(notes) or "* (no cluster CI available)"

    md = f"""# Results: {' vs '.join(markets)}

Generated by `scripts/make_comparison_report.py` from `results/compare/{args.name}/`.
**Common period:** {start} .. {end} (trading days: {', '.join(f'{m} {int(d)}' for m, d in days.items())}).
Each market runs on its own exchange calendar; every number below is restricted to the
dates both markets traded through.

**Official gate verdict (spec M5, from selection_gate.py on each market's own span):**
`{verdict.lstrip('> ')}`

## 1. Calibration: do the intervals cover 90% of outcomes?
![calibration](calibration.png)

{md_table(cal_t)}

## 2. Trade selection: accepted vs rejected (A3 ACI gate, counterfactual w = 1)
![selection](selection.png)

{md_table(sel_t, "{:+.5f}")}

### What the uncertainty means
The **official verdict uses the pre-registered trade-level CI** (spec Section 8). The
window-cluster CI is additional robustness evidence only; it has no role in the verdict
unless the protocol is formally updated.

{uncertainty}

## 3. Strategy performance
![sharpe](sharpe.png)

{md_table(perf_t.join(trades_t))}

## Experiment version
Report generated at commit `{git_head()}` from these results folders:

{version_table(markets)}

`-dirty` would mean the results were produced from uncommitted code. Re-running
`run_walkforward.py` at the listed commit on data with the listed checksums should
reproduce these numbers exactly (the pipeline is deterministic; seeds come from config).

## How to read this
* **Coverage** close to 0.90 = intervals are honest. C2 (ACI) should be closer than C1.
* **Selection** is the gate's real test: if the CI crosses 0, accepted trades are not
  reliably better than rejected ones. `diff_ci_low/high` is the pre-registered
  trade-level CI (spec Section 8) and drives the verdict. `diff_ci_cluster_*` resamples
  whole windows, because trades in one window share a model and a market spell; it is
  the more honest (wider) robustness interval.
* **Sharpe** with very few trades (A2-A5) is noisy; compare against P (random placebo).
"""
    (out / "REPORT.md").write_text(md, encoding="utf-8")
    print(f"wrote {out}/REPORT.md and 3 charts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
