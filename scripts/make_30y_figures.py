"""Build the 30-year research figures (PNG) and paper/RAC_SPT_30y_results.pdf.

    python scripts/make_30y_figures.py

Reads only finished outputs under results/. If a figure's source file is missing, that
figure is NOT drawn: the script reports it and lists it on the PDF's last page.
Every plotted table is written to paper/figures/30y/data/ for tests/test_figures_30y.py.
Pass/fail badges come from the verdict CSVs, never from text typed here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt import figures_30y as fg  # noqa: E402

# Reference palette (dataviz skill references/palette.md), categorical slots in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#ececec"
GOOD, CRITICAL, BAND = "#0aac23", "#dc3c3d", "#f1f1f1"

FIG_DIR = Path("paper/figures/30y")
DATA_DIR = FIG_DIR / "data"
PDF_PATH = Path("paper/RAC_SPT_30y_results.pdf")
RUNS = {"us_30y": "69 names (today's S&P 100 survivors)",
        "us_30y_pit": "56 names (S&P 500 members on 1996-01-02)"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "text.color": TEXT,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2.0, "figure.dpi": 110,
})

MISSING: list = []
MADE: list = []


def need(*paths) -> bool:
    gone = [str(p) for p in paths if not Path(p).exists()]
    MISSING.extend(gone)
    return not gone


def badge(ax, text: str, passed: bool, y: float = 1.02) -> None:
    """Status as icon + word + colour, never colour alone."""
    ax.text(0.0, y, ("✓ PASS  " if passed else "✗ FAIL  ") + text, transform=ax.transAxes,
            fontsize=8.5, fontweight="bold", color=GOOD if passed else CRITICAL,
            va="bottom")


def finish(fig, name: str, pdf: PdfPages, source: str) -> None:
    fig.text(0.01, -0.01, f"Source: {source}", fontsize=7, color=TEXT2, va="top")
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    pdf.savefig(fig, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    MADE.append(path)


def stress_bands(ax, periods: dict, years: bool) -> None:
    for name in ("dotcom_crash", "financial_crisis", "covid_crash"):
        a, b = (pd.Timestamp(x) for x in periods[name])
        x0, x1 = (a.year + a.dayofyear / 366, b.year + b.dayofyear / 366) if years else (a, b)
        ax.axvspan(x0, x1, color=BAND, zorder=0, lw=0)
        ax.text(x0, 0.01, name.replace("_", " "), transform=ax.get_xaxis_transform(),
                fontsize=7, color=TEXT2, rotation=90, va="bottom", ha="right")


# ----------------------------------------------------------------------------------


def fig1_coverage(pdf, periods):
    srcs = [Path(f"results/{r}/forecasts.csv") for r in RUNS]
    if not need(*srcs):
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (run, label), src in zip(axes, RUNS.items(), srcs):
        t = fg.coverage_by_year(pd.read_csv(src, usecols=["date", "mode", "target", "covered"]))
        t.to_csv(DATA_DIR / f"fig1_coverage_by_year_{run}.csv")
        x = t.index + 0.5
        stress_bands(ax, periods, years=True)
        ax.axhline(0.90, color=TEXT2, lw=1, ls="--")
        ax.text(0.99, 0.90, "nominal 0.90", transform=ax.get_yaxis_transform(),
                fontsize=7, color=TEXT2, ha="right", va="bottom",
                bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))
        for i, mode in enumerate(t.columns):
            ax.plot(x, t[mode], color=SERIES[i], marker="o", ms=4, label=fg.MODE_LABEL[mode])
        ax.set_title(label, loc="left")
        ax.set_xlabel("year")
    axes[0].set_ylabel("share of matured forecasts inside the 90% interval")
    axes[0].legend(loc="lower right")
    fig.suptitle("1. Prediction-interval coverage by year, 1998-2026 (C1 / C2 / C3, abs score)",
                 x=0.01, ha="left", fontweight="bold")
    finish(fig, "fig1_coverage_over_time", pdf, " , ".join(map(str, srcs)))


def fig2_covid(pdf):
    srcs = [Path(f"results/{r}/confidence/phase7_crash_weekly.csv") for r in RUNS]
    if not need(*srcs):
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2]})
    for j, ((run, label), src) in enumerate(zip(RUNS.items(), srcs)):
        w = pd.read_csv(src, parse_dates=["date"])
        w[["date", "abs_err", "half_width", "coverage", "n"]].to_csv(
            DATA_DIR / f"fig2_covid_weekly_{run}.csv", index=False)
        a, b = axes[0, j], axes[1, j]
        a.plot(w["date"], w["abs_err"], color=SERIES[1], marker="o", ms=4,
               label="mean |error| of the forecast")
        a.plot(w["date"], w["half_width"], color=SERIES[0], marker="o", ms=4,
               label="mean interval half-width")
        a.fill_between(w["date"], w["half_width"], w["abs_err"],
                       where=w["abs_err"] > w["half_width"], color=CRITICAL, alpha=0.12,
                       lw=0, label="error larger than half-width")
        a.set_title(label, loc="left")
        a.set_ylabel("log-spread units (5-day)")
        b.axhline(0.90, color=TEXT2, lw=1, ls="--")
        b.plot(w["date"], w["coverage"], color=SERIES[2], marker="o", ms=4)
        b.set_ylabel("weekly coverage (C2)")
        b.set_ylim(0, 1.05)
        lo = w.loc[w["coverage"].idxmin()]
        b.annotate(f"{lo['coverage']:.0%} in week of {lo['date']:%d %b}",
                   (lo["date"], lo["coverage"]), xytext=(10, -2), textcoords="offset points",
                   fontsize=7.5, color=TEXT)
        for ax in (a, b):
            ax.axvspan(pd.Timestamp("2020-02-19"), pd.Timestamp("2020-03-23"),
                       color=BAND, zorder=0, lw=0)
    axes[0, 0].legend(loc="upper left", fontsize=7.5)
    fig.autofmt_xdate()
    fig.suptitle("2. COVID crash (Jan-Jun 2020): forecast errors outran the C2 ACI interval",
                 x=0.01, ha="left", fontweight="bold")
    finish(fig, "fig2_covid_crash", pdf, " , ".join(map(str, srcs)))


def fig3_regime(pdf):
    srcs = [Path(f"results/{r}/coverage.csv") for r in RUNS]
    if not need(*srcs):
        return
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvline(0.90, color=TEXT2, lw=1, ls="--")
    regimes = ["bull", "sideways", "bear"]
    for i, ((run, label), src) in enumerate(zip(RUNS.items(), srcs)):
        t = fg.regime_coverage(pd.read_csv(src))
        t.to_csv(DATA_DIR / f"fig3_regime_coverage_{run}.csv")
        y = [k + (0.12 if i else -0.12) for k in range(3)]
        ax.scatter(t["picp"], y, s=60, color=SERIES[i], zorder=3, label=label,
                   edgecolor="white", linewidth=1.5)
        for yy, (_, r) in zip(y, t.iterrows()):
            ax.text(r["picp"] + 0.0006, yy, f"{r['picp']:.3f}  (n={int(r['n']):,})",
                    va="center", fontsize=7.5, color=TEXT)
    ax.set_yticks(range(3), regimes)
    ax.set_xlim(0.875, 0.905)
    ax.set_xlabel("C3 Regime-ACI coverage of the 90% interval (dashed = nominal 0.90)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center left", fontsize=7.5)
    ax.set_title("3. Regime-ACI coverage per HMM regime, 1998-2026", loc="left",
                 fontweight="bold")
    finish(fig, "fig3_regime_aci_coverage", pdf, " , ".join(map(str, srcs)))


def reliability_fig(pdf, name, title, files, p_col, y_col, ylab, badges, n_bins, src_note):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    for i, (ax, (run, label), f) in enumerate(zip(axes, RUNS.items(), files)):
        pred = pd.read_csv(f)
        t = fg.calibration_bins(pred, p_col, y_col, n_bins)
        t.to_csv(DATA_DIR / f"{name}_{run}.csv", index=False)
        lo = min(t["mean_p"].min(), (t["realised"] - 2 * t["se"]).min()) - 0.03
        hi = max(t["mean_p"].max(), (t["realised"] + 2 * t["se"]).max()) + 0.03
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, ls="--")
        ax.text(hi, hi, "perfect calibration ", fontsize=7, color=TEXT2, ha="right",
                va="bottom")
        base = pred["base_rate"].mean()
        ax.axhline(base, color=TEXT2, lw=1, ls=":")
        ax.text(lo, base, f" training base rate {base:.3f}", fontsize=7, color=TEXT2,
                va="bottom")
        ax.errorbar(t["mean_p"], t["realised"], yerr=2 * t["se"], fmt="o", ms=6,
                    color=SERIES[i], ecolor=SERIES[i], elinewidth=1, capsize=0,
                    mec="white", mew=1.2, label=f"{n_bins} equal-count bins, ±2 SE")
        nb = len(badges[run])
        ax.set_title(label, loc="left", pad=10 + 15 * nb)
        ax.set_xlabel("predicted probability (walk-forward, out of sample)")
        for k, (txt, ok) in enumerate(badges[run]):
            badge(ax, txt, ok, y=1.015 + 0.055 * (nb - 1 - k))
        ax.legend(loc="lower right", fontsize=7.5)
    axes[0].set_ylabel(ylab)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", y=1.15)
    finish(fig, name, pdf, src_note)


def fig4_pprofit(pdf, n_bins):
    files = [Path(f"results/research_30y/phases10-16/h3_predictions_{r}_vn.csv") for r in RUNS]
    vfile = Path("results/research_30y/phases10-16/verdict.csv")
    if not need(*files, vfile):
        return
    v = pd.read_csv(vfile)
    badges = {}
    for run in RUNS:
        r = f"{run}_vn"
        h3a, h3b, h4 = (fg.verdict_lookup(v, h, r) for h in ("H3a", "H3b", "H4"))
        badges[run] = [(f"H3a Brier skill vs base rate = {h3a['value']:+.4f}", bool(h3a["pass"])),
                       (f"H3b top-minus-bottom quintile win rate = {h3b['value']:+.3f}",
                        bool(h3b["pass"])),
                       (f"H4 decision engine mean net return = {h4['value']:+.4%}",
                        bool(h4["pass"]))]
    reliability_fig(pdf, "fig4_pprofit_calibration",
                    "4. P(profit) calibration: predicted vs realised after-cost win rate "
                    "(A3 signals, vol-norm runs)", files, "p_primary", "win",
                    "realised share with net return > 0", badges, n_bins,
                    " , ".join(map(str, [*files, vfile])))


def fig5_l2(pdf, n_bins):
    files = [Path(f"results/research_30y/addendum_b/pred_L2_convergence_{r}.csv") for r in RUNS]
    vfile = Path("results/research_30y/addendum_b/verdict.csv")
    if not need(*files, vfile):
        return
    v = pd.read_csv(vfile)
    badges = {}
    for run in RUNS:
        b1 = fg.verdict_lookup(v, "B1 L2_convergence", run)
        b2 = fg.verdict_lookup(v, "B2 L2_convergence", run)
        badges[run] = [(f"B1 convergence predictable: Brier skill {b1['bss']:+.4f}",
                        bool(b1["pass"])),
                       (f"B2 traded signals profitable: mean {b2['mean_net_ret']:+.4%}, "
                        f"p={b2['p_value']:.2f}", bool(b2["pass"]))]
    reliability_fig(pdf, "fig5_l2_convergence",
                    "5. L2: predicted vs realised convergence rate (A5 signals, C3 features)",
                    files, "p_primary", "win", "realised share that converged", badges,
                    n_bins, " , ".join(map(str, [*files, vfile])))


def fig6_equity(pdf):
    srcs = [Path(f"results/{r}/returns.csv") for r in RUNS]
    sums = [Path(f"results/{r}/summary.csv") for r in RUNS]
    if not need(*srcs, *sums):
        return
    cols = ["A0_zscore", "A3_cp_aci", "A5_racspt"]
    names = {"A0_zscore": "A0 z-score", "A3_cp_aci": "A3 conformal ACI gate",
             "A5_racspt": "A5 RAC-SPT (full)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (run, label), src, sm in zip(axes, RUNS.items(), srcs, sums):
        ret = pd.read_csv(src, index_col=0, parse_dates=True)
        s = pd.read_csv(sm, index_col=0)
        eq = fg.equity_curves(ret, cols)
        eq.to_csv(DATA_DIR / f"fig6_equity_{run}.csv")
        ax.axhline(0, color=AXIS, lw=1)
        for i, c in enumerate(cols):
            ax.plot(eq.index, eq[c] * 100, color=SERIES[i], lw=1.6,
                    label=f"{names[c]}  (Sharpe {s.loc[c, 'sharpe']:+.2f})")
        ends = sorted(((eq[c].iloc[-1] * 100, c) for c in cols))
        gap = 0.04 * (eq.max().max() - eq.min().min()) * 100
        placed = []
        for v, c in ends:
            y = v if not placed or v - placed[-1] >= gap else placed[-1] + gap
            placed.append(y)
            ax.text(eq.index[-1], y, f" {eq[c].iloc[-1]:+.1%}", fontsize=7.5,
                    color=TEXT, va="center")
        ax.set_title(label, loc="left")
        ax.set_ylabel("cumulative net return, % (after costs)")
        ax.legend(loc="lower left", fontsize=7.5)
    fig.suptitle("6. Walk-forward equity, net of costs (c_leg 5 bp, slippage 2 bp), 1998-2026",
                 x=0.01, ha="left", fontweight="bold")
    finish(fig, "fig6_equity_curves", pdf, " , ".join(map(str, [*srcs, *sums])))


def cover_page(pdf):
    rows = []
    for f, cols in ((Path("results/research_30y/phases10-16/verdict.csv"), "value"),
                    (Path("results/research_30y/addendum_b/verdict.csv"), None)):
        if not need(f):
            continue
        v = pd.read_csv(f)
        for _, r in v.iterrows():
            rows.append([r["hypothesis"], r["run"], "✓ PASS" if r["pass"] else "✗ FAIL"])
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.06, 0.95, "RAC-SPT: 30-year US exploration (1996-2026)", fontsize=16,
             fontweight="bold")
    fig.text(0.06, 0.925, "Exploratory, NOT pre-registered in the frozen study. "
             "Universe is survivorship-biased (see docs/research_30y/).",
             fontsize=8.5, color=TEXT2)
    fig.text(0.06, 0.905, "Pre-registered hypotheses (docs/research_30y/PREREG_phases10-16.md); "
             "verdicts read from the verdict CSVs:", fontsize=8.5, color=TEXT2)
    ax = fig.add_axes([0.06, 0.08, 0.88, 0.8]); ax.axis("off")
    if rows:
        tb = ax.table(cellText=rows, colLabels=["hypothesis", "run", "result"],
                      loc="upper left", colWidths=[0.62, 0.22, 0.16], cellLoc="left")
        tb.auto_set_font_size(False); tb.set_fontsize(8)
        for (i, j), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            if i > 0 and j == 2:
                cell.get_text().set_color(GOOD if "PASS" in cell.get_text().get_text()
                                          else CRITICAL)
                cell.get_text().set_fontweight("bold")
    pdf.savefig(fig); plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path("configs/history_audit.yaml").read_text())
    periods = cfg["confidence_report"]["periods"]
    n_bins = int(cfg["figures_30y"]["calibration_bins"])
    with PdfPages(PDF_PATH) as pdf:
        cover_page(pdf)
        fig1_coverage(pdf, periods)
        fig2_covid(pdf)
        fig3_regime(pdf)
        fig4_pprofit(pdf, n_bins)
        fig5_l2(pdf, n_bins)
        fig6_equity(pdf)
        if MISSING:
            fig = plt.figure(figsize=(8.5, 4)); fig.text(
                0.05, 0.9, "Figures NOT drawn - missing source files:\n" + "\n".join(MISSING),
                va="top", fontsize=9, color=CRITICAL)
            pdf.savefig(fig); plt.close(fig)
    for p in MADE:
        print(f"wrote {p.resolve()}")
    print(f"wrote {PDF_PATH.resolve()}  ({len(MADE)} figures + cover page)")
    if MISSING:
        print("MISSING source files (figures skipped):\n  " + "\n  ".join(MISSING))
    return 1 if MISSING else 0


if __name__ == "__main__":
    raise SystemExit(main())
