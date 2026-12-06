"""Figures for Step 5 (explicit costs) and Step 9 (paper-trading replay).

    python scripts/make_step5_figures.py

Reads only finished outputs (never re-runs an experiment):
  results/research_30y/step5_costs_v1/{cost_sensitivity.csv, <run>/returns.csv, <run>/events.csv}
  results/research_30y/paper_replay_v1/{replay_check.csv, ledger/}
Writes paper/figures/step5/*.png, the plotted tables to paper/figures/step5/data/, and
paper/RAC_SPT_step5_results.pdf. Same palette and conventions as make_30y_figures.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt import figures_30y as fg  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#ececec"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
NEUTRAL = "#9a9a9a"

S5 = Path("results/research_30y/step5_costs_v1")
REPLAY = Path("results/research_30y/paper_replay_v1")
FIG_DIR = Path("paper/figures/step5")
DATA_DIR = FIG_DIR / "data"
PDF_PATH = Path("paper/RAC_SPT_step5_results.pdf")
RUNS = {"us_30y": "69 names (S&P 100 survivors)", "us_30y_pit": "56 names (1996 S&P 500 members)"}
SCEN = ["frozen", "xslip", "xbase_d0", "xlo", "xbase", "xhi"]
SCEN_LABEL = {"frozen": "frozen\n5 bp, no slip", "xslip": "slip fix\n6 bp", "xbase_d0":
              "base costs\nNO delay", "xlo": "low\n2.5 bp +1d", "xbase": "base\n3.5 bp +1d",
              "xhi": "high\n4.5 bp +1d"}
STRATS = {"A0_zscore": "A0 z-score (no gate)", "A3_cp_aci": "A3 conformal ACI gate",
          "A5_racspt": "A5 RAC-SPT (full)"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "text.color": TEXT,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2.0, "figure.dpi": 110,
})
MADE: list = []


def finish(fig, name: str, pdf: PdfPages, source: str, y: float = -0.01) -> None:
    fig.text(0.01, y, f"Source: {source}", fontsize=7, color=TEXT2, va="top")
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    pdf.savefig(fig, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    MADE.append(path)


def verdict(ax, text: str, ok: bool) -> None:
    ax.text(0.0, 1.02, ("✓ " if ok else "✗ ") + text, transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", color=GOOD if ok else CRITICAL, va="bottom")


# ----------------------------------------------------------------------------------


def fig7_sharpe(pdf, tab):
    """Sharpe per strategy x scenario: grouped bars, one panel per universe."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, (u, label) in zip(axes, RUNS.items()):
        t = tab[tab["universe"] == u].pivot(index="scenario", columns="strategy",
                                            values="sharpe").reindex(SCEN)[list(STRATS)]
        t.to_csv(DATA_DIR / f"fig7_sharpe_{u}.csv")
        x = np.arange(len(SCEN))
        wd = 0.26
        ax.axhline(0, color=AXIS, lw=1)
        for i, s in enumerate(STRATS):
            ax.bar(x + (i - 1) * wd, t[s], wd - 0.03, color=SERIES[i], label=STRATS[s],
                   edgecolor="white", linewidth=0.5)
        ax.axvspan(1.5, 2.5, color="#f6f6f6", zorder=0, lw=0)
        ax.set_xticks(x, [SCEN_LABEL[s] for s in SCEN], fontsize=7.5)
        ax.set_title(label, loc="left", pad=16)
        verdict(ax, "no scenario significant (all trade p > 0.27)", False)
        ax.set_ylabel("annualised Sharpe, after costs")
    axes[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("7. Sharpe by cost scenario: the 1-day delay, not lower cost, moves Sharpe to ~0",
                 x=0.01, ha="left", fontweight="bold", y=1.03)
    finish(fig, "fig7_sharpe_by_scenario", pdf, f"{S5}/cost_sensitivity.csv")


def fig8_equity(pdf):
    """A5 equity under four cost/delay settings."""
    show = {"frozen": "frozen (5 bp, slippage not charged)",
            "xbase_d0": "base costs, no delay", "xbase": "base costs + 1-day delay",
            "xhi": "high costs + 1-day delay"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    for ax, (u, label) in zip(axes, RUNS.items()):
        cols = {}
        for s in show:
            d = Path(f"results/{u}") if s == "frozen" else S5 / f"{u}_{s}"
            r = pd.read_csv(d / "returns.csv", index_col=0, parse_dates=True)
            cols[s] = fg.equity_curves(r, ["A5_racspt"])["A5_racspt"]
        eq = pd.DataFrame(cols)
        eq.to_csv(DATA_DIR / f"fig8_equity_A5_{u}.csv")
        ax.axhline(0, color=AXIS, lw=1)
        for i, s in enumerate(show):
            ax.plot(eq.index, eq[s] * 100, color=SERIES[i], lw=1.6,
                    label=f"{show[s]}  ({eq[s].iloc[-1]:+.2%})")
        ax.set_title(label, loc="left")
        ax.set_ylabel("A5 cumulative net return, %")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7.5, ncol=1)
    fig.suptitle("8. A5 RAC-SPT equity, 1998-2026: every curve stays within about ±1.5%",
                 x=0.01, ha="left", fontweight="bold")
    finish(fig, "fig8_equity_A5_scenarios", pdf,
           f"results/<universe>/returns.csv, {S5}/<universe>_<scenario>/returns.csv", y=-0.2)


def delay_effect() -> pd.DataFrame:
    """Same signals matched across xbase_d0 and xbase: counterfactual(delay) - (no delay)."""
    rows = []
    for u in RUNS:
        a = pd.read_csv(S5 / f"{u}_xbase_d0/events.csv")
        b = pd.read_csv(S5 / f"{u}_xbase/events.csv")
        a, b = a[a["strategy"] == "A5_racspt"], b[b["strategy"] == "A5_racspt"]
        x = a.merge(b, on=["date", "pair", "window"], suffixes=("_0", "_1"))
        diff = (x["counterfactual_net_return_1"] - x["counterfactual_net_return_0"]) * 1e4
        for grp, m in (("all z-signals", np.ones(len(x), bool)),
                       ("gate-accepted (A5)", x["accepted_0"].to_numpy(bool))):
            d = diff[m].dropna()
            se = d.std(ddof=1) / np.sqrt(len(d))
            rows.append({"universe": u, "group": grp, "n": len(d), "mean_bp": d.mean(),
                         "ci_low": d.mean() - 1.96 * se, "ci_high": d.mean() + 1.96 * se,
                         "t": stats.ttest_1samp(d, 0).statistic})
    return pd.DataFrame(rows)


def fig9_delay(pdf):
    t = delay_effect()
    t.to_csv(DATA_DIR / "fig9_delay_effect.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(t))[::-1]
    for yi, (_, r) in zip(y, t.iterrows()):
        c = SERIES[0] if r["universe"] == "us_30y" else SERIES[1]
        ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=c, lw=2)
        ax.plot(r["mean_bp"], yi, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.text(max(r["ci_high"], 0) + 3, yi, f"{r['mean_bp']:+.1f} bp  (t = {r['t']:.2f}, "
                f"n = {r['n']})", va="center", fontsize=8)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, [f"{RUNS[r.universe].split(' (')[0]}: {r.group}" for r in t.itertuples()])
    ax.set_xlabel("per-signal effect of the 1-day delay on net return, bp (95% CI)")
    ax.set_xlim(right=ax.get_xlim()[1] + 40)
    ax.grid(axis="y", visible=False)
    ax.text(0.0, 1.02, "EXPLORATORY: found after looking, not pre-registered - a hypothesis, "
            "not a result", transform=ax.transAxes, fontsize=8.5, fontweight="bold",
            color=CRITICAL, va="bottom")
    fig.suptitle("9. Why the delay helps: it does nothing on average, but helps the signals "
                 "the gate accepts", x=0.01, ha="left", fontweight="bold", y=1.04)
    finish(fig, "fig9_delay_effect", pdf, f"{S5}/<universe>_xbase[_d0]/events.csv (matched signals)")


def fig10_tests(pdf, tab):
    """Placebo percentile and trade p-value for A3/A5 across scenarios."""
    g = tab[tab["strategy"].isin(["A3_cp_aci", "A5_racspt"])]
    g = g[["universe", "scenario", "strategy", "placebo_pct", "trade_p_gt0"]]
    g.to_csv(DATA_DIR / "fig10_tests.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    x = np.arange(len(SCEN))
    for ax, col, ref, ylab, note in (
            (axes[0], "placebo_pct", 95, "percentile vs 200 random gates",
             "skill needs > 95th percentile"),
            (axes[1], "trade_p_gt0", 0.05, "p-value, mean trade net return > 0",
             "significance needs p < 0.05")):
        ax.axhline(ref, color=CRITICAL, lw=1, ls="--")
        ax.text(len(SCEN) - 0.5, ref, note, color=CRITICAL, fontsize=7.5, ha="right",
                va="bottom")
        i = 0
        for u, mk in (("us_30y", "o"), ("us_30y_pit", "s")):
            for s in ("A3_cp_aci", "A5_racspt"):
                v = g[(g["universe"] == u) & (g["strategy"] == s)].set_index("scenario")
                v = v.reindex(SCEN)[col]
                ax.plot(x, v, marker=mk, color=SERIES[i], lw=1.2, ms=6, mec="white",
                        label=f"{s.split('_')[0]}  {RUNS[u].split(' (')[0]}")
                i += 1
        ax.set_xticks(x, [SCEN_LABEL[s] for s in SCEN], fontsize=7.5)
        ax.set_ylabel(ylab)
        verdict(ax, "no point crosses the line", False)
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(0, 1)
    axes[0].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    fig.suptitle("10. Significance by scenario: the gate is never better than random, and "
                 "no profit is significant", x=0.01, ha="left", fontweight="bold", y=1.03)
    finish(fig, "fig10_significance", pdf, f"{S5}/cost_sensitivity.csv")


def fig11_replay(pdf):
    """Paper pipeline replay vs walk-forward: example pair + the 18 checks."""
    chk = pd.read_csv(REPLAY / "replay_check.csv")
    pred = pd.concat([pd.read_csv(f) for f in sorted((REPLAY / "ledger/days").glob(
        "*/predictions.csv"))], ignore_index=True)
    pred["date"] = pd.to_datetime(pred["date"])
    wf = pd.read_csv(S5 / "us_30y_xbase/forecasts.csv", parse_dates=["date"])
    wf = wf[(wf["window"] == 17) & (wf["mode"] == "regime_aci")]
    pair = pred[pred["decision"] != "NO_TRADE"]["pair"].value_counts().index[0]
    p = pred[pred["pair"] == pair].set_index("date")
    w = wf[wf["pair"] == pair].set_index("date")
    out = p[["zscore", "y_hat", "lower_90", "upper_90", "decision"]].join(
        w[["y_hat", "lower", "upper"]].add_suffix("_walkforward"))
    out.to_csv(DATA_DIR / "fig11_replay_example.csv")
    chk.to_csv(DATA_DIR / "fig11_replay_checks.csv", index=False)

    fig = plt.figure(figsize=(11.5, 9.0))
    ax = fig.add_axes([0.06, 0.58, 0.9, 0.34])
    ax.fill_between(p.index, p["lower_90"], p["upper_90"], color=SERIES[0], alpha=0.18, lw=0,
                    label="paper pipeline 90% interval")
    ax.plot(p.index, p["y_hat"], color=SERIES[0], lw=2, label="paper pipeline forecast")
    ax.plot(w.index, w["y_hat"], color=SERIES[1], lw=0, marker=".", ms=4,
            label="walk-forward forecast (research run)")
    for dec, mk, c in (("BUY_SPREAD", "^", GOOD), ("SELL_SPREAD", "v", CRITICAL)):
        d = p[p["decision"] == dec]
        if not len(d):
            continue
        ax.plot(d.index, d["y_hat"], mk, color=c, ms=10, mec="white", label=dec)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_ylabel("5-day spread change (log)")
    ax.set_title(f"Replay of window 17 (2007), pair {pair}: the two forecasts are identical",
                 loc="left")
    ax.legend(fontsize=7.5, ncol=3, loc="lower left")
    ax2 = fig.add_axes([0.06, 0.03, 0.9, 0.46]); ax2.axis("off")
    rows = [[r.check, "✓ PASS" if r.ok else "✗ FAIL", "" if pd.isna(r.detail) else r.detail]
            for r in chk.itertuples()]
    tb = ax2.table(cellText=rows, colLabels=["check (paper pipeline vs walk-forward)", "result",
                                             "detail"], loc="upper left",
                   colWidths=[0.55, 0.1, 0.35], cellLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(7)
    tb.scale(1, 1.25)
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if i > 0 and j == 1:
            cell.get_text().set_color(GOOD if "PASS" in cell.get_text().get_text() else CRITICAL)
            cell.get_text().set_fontweight("bold")
    fig.suptitle(f"11. Paper-trading pipeline reproduces the backtest: "
                 f"{int(chk['ok'].sum())}/{len(chk)} checks pass", x=0.01, ha="left",
                 fontweight="bold", y=0.97)
    finish(fig, "fig11_paper_replay", pdf,
           f"{REPLAY}/replay_check.csv, {REPLAY}/ledger, {S5}/us_30y_xbase/forecasts.csv")


def cover(pdf, tab):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.06, 0.95, "RAC-SPT: Step 5 (realistic costs) and Step 9 (paper trading)",
             fontsize=15, fontweight="bold")
    lines = [
        "Exploratory 30-year US study; universe is survivorship-biased (see docs/research_30y/).",
        "",
        "STEP 5 - explicit costs, 1998-2026 walk-forward, 56 windows",
        "  per side = commission 0.5 + half-spread 1/2/3 + slippage 1 bp; borrow 0.25/0.5/1%/yr;",
        "  1-day execution delay. Audit: 54/54 checks pass, no cost counted twice.",
        "",
        "  A5 RAC-SPT Sharpe        frozen    slip fix   base no-delay   low    base    high",
    ]
    for u in RUNS:
        t = tab[(tab["universe"] == u) & (tab["strategy"] == "A5_racspt")].set_index("scenario")
        lines.append(f"  {RUNS[u].split(' (')[0]:<22}" + "".join(
            f"{t.loc[s, 'sharpe']:+9.3f}" for s in SCEN))
    lines += [
        "",
        "  Verdict: about break-even; no scenario significant; gate = random (placebo ~50th pct).",
        "  The move to ~0 comes from the 1-day delay, not from cost (exploratory, Fig. 9).",
        "  Decision: NO_TRADE (unchanged).",
        "",
        "STEP 9 - paper trading v1 (A5 + Regime-ACI, base costs, 69 names, start 2026-12-07)",
        "  Frozen: manifest with code/config hashes, tag paper-v1. No day recorded yet.",
        "  Replay of a historical window reproduces the walk-forward exactly (Fig. 11).",
        "",
        "These are implementation and backtest results. They are NOT evidence of profit.",
    ]
    fig.text(0.06, 0.9, "\n".join(lines), va="top", fontsize=9, family="monospace")
    pdf.savefig(fig); plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tab = pd.read_csv(S5 / "cost_sensitivity.csv")
    with PdfPages(PDF_PATH) as pdf:
        cover(pdf, tab)
        fig7_sharpe(pdf, tab)
        fig8_equity(pdf)
        fig9_delay(pdf)
        fig10_tests(pdf, tab)
        fig11_replay(pdf)
    for p in MADE:
        print(f"wrote {p.resolve()}")
    print(f"wrote {PDF_PATH.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
