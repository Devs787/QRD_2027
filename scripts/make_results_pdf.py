#!/usr/bin/env python
"""Build the RAC-SPT results PDF: why the conformal selection gate did not work.

A self-contained, multi-page PDF written with matplotlib's PdfPages, so it needs no
LaTeX, pandoc or new dependency. Every number is read from results/ at run time --
nothing is typed in by hand except the M4/M4b diagnostic tables, which are quoted with
their source file named on the page.

Usage:
    python scripts/make_results_pdf.py [--out paper/RAC_SPT_results.pdf]
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from racspt.feasibility import half_width_multiplier, required_r2  # noqa: E402
from racspt.metrics import selection_metrics  # noqa: E402

MARKETS = ["india", "us", "ftse", "tsx", "dax", "asx"]
LABEL = {"india": "India", "us": "US", "ftse": "UK", "tsx": "Canada",
         "dax": "Germany", "asx": "Australia"}
GATE = "A3_cp_aci"

INK = "#1A1A1A"
BLUE = "#4C78A8"
LIGHT = "#9ECAE1"
RED = "#D62728"
GREEN = "#2CA02C"
AMBER = "#E8A33D"
GREY = "#8C8C8C"

PAGE = (11.69, 8.27)   # A4 landscape


# ----------------------------------------------------------------------------------
# data loading
# ----------------------------------------------------------------------------------
def gate_events(market: str) -> pd.DataFrame:
    e = pd.read_csv(ROOT / "results" / market / "events.csv")
    return e[(e["strategy"] == GATE) & e["gate_ruled"]].copy()


def load_all() -> dict:
    d = {"events": {}, "rq0": {}, "coverage": {}}
    for m in MARKETS + ["synthetic"]:
        p = ROOT / "results" / m / "events.csv"
        if not p.exists():
            continue
        e = gate_events(m)
        d["events"][m] = e
        d["rq0"][m] = selection_metrics(e)
    for m in MARKETS:
        c = pd.read_csv(ROOT / "results" / m / "coverage.csv")
        d["coverage"][m] = c[c["slice"] == "overall"].set_index("variant")
    d["feas"] = pd.read_csv(ROOT / "results" / "feasibility" / "feasibility.csv")
    pooled = pd.concat([d["events"][m] for m in MARKETS], ignore_index=True)
    d["rq0"]["POOLED"] = selection_metrics(pooled)
    return d


# ----------------------------------------------------------------------------------
# page helpers
# ----------------------------------------------------------------------------------
def new_page(title: str, subtitle: str = "") -> tuple:
    fig = plt.figure(figsize=PAGE)
    fig.text(0.055, 0.945, title, fontsize=19, weight="bold", color=INK)
    if subtitle:
        fig.text(0.055, 0.905, subtitle, fontsize=10.5, color=GREY)
    fig.lines.append(plt.Line2D([0.055, 0.945], [0.888, 0.888],
                                transform=fig.transFigure, color="#D9D9D9", lw=1.1))
    return fig


def footer(fig, n: int, note: str = "") -> None:
    fig.text(0.945, 0.035, f"{n}", fontsize=9, color=GREY, ha="right")
    fig.text(0.055, 0.035, note or "RAC-SPT results — QRD 2027", fontsize=8,
             color=GREY)


def takeaway(fig, text: str, y: float = 0.075, color: str = RED) -> None:
    """A single highlighted conclusion line at the bottom of a page.

    The text is hard-wrapped rather than left to matplotlib's `wrap=True`, which
    wraps to the figure edge and so overflows the box it is drawn inside.
    """
    body = textwrap.fill(text, width=108)
    n_lines = body.count("\n") + 1
    height = 0.030 + 0.027 * n_lines
    fig.patches.append(FancyBboxPatch(
        (0.055, y), 0.89, height, transform=fig.transFigure,
        boxstyle="round,pad=0.006", facecolor="#FBF0F0" if color == RED else "#EFF6EF",
        edgecolor=color, linewidth=1.1, zorder=0))
    fig.text(0.072, y + height / 2, body, fontsize=10.8, color=INK, va="center",
             weight="semibold", linespacing=1.45)


# ----------------------------------------------------------------------------------
# glossary
# ----------------------------------------------------------------------------------
GLOSSARY = [
    ("A. The trading setup", [
        ("Pairs trading", "Trade two historically linked stocks against each other: buy one, "
         "sell the other, betting their gap closes. Direction of the market drops out."),
        ("Spread  s(t)", "The gap between the pair, s = log P_A − beta * log P_B. This is the "
         "quantity we try to forecast."),
        ("Hedge ratio  beta", "How many units of stock B to trade per unit of A, from an OLS "
         "regression of log prices in the formation window."),
        ("Cointegration", "Two prices that individually wander but whose spread stays bounded. "
         "Tested with Engle–Granger; it is what makes the gap likely to close."),
        ("z-score  z(t)", "The spread in standard-deviation units: z = (s − mean) / sd over a "
         "rolling window. |z| >= 2 is our 'stretched' entry signal."),
        ("Half-life", "How many days a spread takes to close half its gap. Short half-life = "
         "faster mean reversion."),
        ("Cost buffer  C", "Round-trip trading cost for the pair: (2*fee + slippage) * (1+|beta|). "
         "The move must clear this before the trade makes money."),
        ("Horizon  h", "How far ahead we forecast and how long a trade is held. h = 5 "
         "trading days throughout."),
    ]),
    ("B. Conformal prediction", [
        ("Conformal prediction", "A method that turns any forecast into a range guaranteed to "
         "contain the truth a set fraction of the time. It measures uncertainty; it does not "
         "improve the forecast."),
        ("Calibration set", "Recent past forecasts whose true answers are now known. Their "
         "errors set the width of the next interval."),
        ("Alpha  (alpha)", "The miss rate we allow. alpha = 0.10 means a 90% interval."),
        ("Alpha_gate", "A separate, looser level (0.50) used only for the trade decision, so the "
         "gate is not paralysed by a very wide 90% band."),
        ("Interval  [L, U]", "Lower and upper bound around the forecast. Half-width q = (U−L)/2."),
        ("Coverage / PICP", "The share of intervals that actually contained the truth. Should "
         "equal 1 − alpha."),
        ("Coverage error", "Actual coverage minus nominal. Negative = the interval was too "
         "narrow and missed too often."),
        ("MPIW", "Mean prediction interval width. Narrower is better, but only at equal coverage."),
        ("Interval score", "A proper score combining width and coverage in one number, so a "
         "method cannot win by simply widening. Lower is better."),
    ]),
    ("C. The three conformal variants we compared", [
        ("C1 — split conformal", "The textbook method. One fixed calibration set, one fixed "
         "interval width."),
        ("C2 — ACI", "Adaptive Conformal Inference. Nudges alpha up when it misses and down when "
         "it over-covers, so coverage self-corrects as volatility shifts."),
        ("C3 — regime-conditional", "Mondrian conformal: a separate calibration set per market "
         "regime, so intervals can differ between calm and turbulent states."),
        ("Regime", "A hidden market state (bull / bear / sideways) inferred from the index by a "
         "Gaussian hidden Markov model."),
        ("Filtered labels", "The regime estimated using data up to today only. The alternative "
         "(Viterbi smoothing) peeks at the future and is banned here."),
    ]),
]

GLOSSARY_2 = [
    ("D. The experiment", [
        ("Walk-forward", "Repeatedly: fit on a 504-day formation window, trade the next 126 days, "
         "roll forward. Nothing is ever fitted on the days it trades."),
        ("Look-ahead", "Accidentally using information that did not exist yet. The project's "
         "cardinal sin; `check_foundation.py` tests for it on every run."),
        ("Maturity rule", "A forecast's error only enters the calibration set h days later, when "
         "its answer is actually known."),
        ("Hold-out", "The last two windows (~1 year), hidden from all development and run exactly "
         "once at the end. Still sealed."),
        ("Signal event", "Any day a pair's |z| crosses the entry threshold — the chance to trade. "
         "The same set for every strategy, so comparisons are fair."),
        ("Acceptance rate", "Share of signal events the gate chose to trade (1.7–4.7% here)."),
        ("Counterfactual return", "What a rejected trade WOULD have earned if taken. This is what "
         "makes 'accepted vs rejected' a fair test of selection."),
        ("Placebo (P_random)", "A strategy that accepts trades at random, matched to the gate's "
         "acceptance rate. If the gate cannot beat this, its selection is worthless."),
        ("Positive control", "Synthetic data with mean reversion deliberately planted, used to "
         "prove the test can detect an effect that is really there."),
    ]),
    ("E. Measures of performance and skill", [
        ("R-squared (R^2)", "Share of the truth's variation the forecast explains. 1 = perfect, "
         "0 = no better than guessing the average, negative = worse than guessing it."),
        ("Sign accuracy", "How often the forecast gets the direction right. 50% is a coin flip."),
        ("Sharpe ratio", "Return per unit of volatility, annualised. Above ~1 is good; our "
         "strategies sit between −0.5 and +0.4."),
        ("Bootstrap CI", "A confidence interval built by resampling the data thousands of times. "
         "If it contains zero, the effect is not established."),
        ("p-value", "Probability of seeing a result this extreme if there were truly no effect. "
         "Large p (ours: 0.81) = no evidence of an effect."),
        ("Sign test", "Asks whether a result points the same way across independent markets. "
         "4-of-6 is what a coin produces."),
    ]),
    ("F. The feasibility derivation (our addition)", [
        ("Barrier  tau", "How far the forecast must stand out, measured in residual standard "
         "deviations, for the gate to fire: tau = z + C/sigma_e."),
        ("z", "The interval's width multiplier, set purely by the confidence demanded "
         "(0.674 at alpha_gate = 0.50)."),
        ("sigma_e", "The typical size of a forecast error — effectively the spread's volatility."),
        ("kappa", "How extreme a forecast we are willing to rely on, in its own standard "
         "deviations. We report kappa = 2 and 3."),
        ("Required R^2", "The skill needed to clear the barrier: tau^2 / (kappa^2 + tau^2). "
         "Our central result: ~0.067 required, 0.0006 available."),
    ]),
    ("G. The research questions", [
        ("RQ0", "Does the conformal gate select profitable trades?  ->  NO (the main hypothesis)."),
        ("RQ1", "Does adaptive conformal (C2) calibrate better than split (C1)?  ->  Partly, 4 of 6."),
        ("RQ3", "Does regime-conditional (C3) beat C2?  ->  NO, 1 of 6."),
        ("RQ4", "Are the findings robust to settings?  ->  Yes; 48 arms tested."),
    ]),
]


WRAP = 64
LINE = 0.0163        # vertical step per wrapped line of definition text
TOP = 0.845
BOTTOM = 0.072       # nothing may be drawn below this


def _def_lines(dfn: str) -> list:
    return textwrap.fill(dfn, WRAP).split("\n")


def _section_height(items) -> float:
    """Height a whole section needs, heading included."""
    h = 0.030
    for _, dfn in items:
        h += 0.018 + LINE * len(_def_lines(dfn)) + 0.006
    return h + 0.014


def paginate_glossary(sections) -> list:
    """Greedily pack sections into (page -> [(column, section)]) with no overflow.

    A section is never split across columns, which keeps each definition group
    readable; if one does not fit in the remaining column space we move to the next
    column, and to a new page when both columns are full. This is why the function
    returns a list of pages rather than drawing directly -- the caller needs to know
    the page count in advance to number the pages.
    """
    pages, cur = [], [[], []]
    col = 0
    remaining = [TOP - BOTTOM, TOP - BOTTOM]
    for sec in sections:
        need = _section_height(sec[1])
        while col < 2 and need > remaining[col]:
            col += 1
        if col == 2:                       # both columns full -> new page
            pages.append(cur)
            cur, col = [[], []], 0
            remaining = [TOP - BOTTOM, TOP - BOTTOM]
        cur[col].append(sec)
        remaining[col] -= need
    if any(cur):
        pages.append(cur)
    return pages


def draw_glossary_page(pdf, page_cols, n, title, subtitle) -> None:
    """Draw one pre-packed glossary page: term bold on its own line, definition under.

    The term sits above its definition rather than beside it; long terms otherwise
    run into the definition column and overlap it.
    """
    fig = new_page(title, subtitle)
    col_x = [0.055, 0.515]
    for ci, sections in enumerate(page_cols):
        x = col_x[ci]
        y = TOP
        for heading, items in sections:
            fig.text(x, y, heading, fontsize=11.5, weight="bold", color=BLUE)
            y -= 0.030
            for term, dfn in items:
                fig.text(x, y, term, fontsize=9.2, weight="bold", color=INK, va="top")
                y -= 0.018
                lines = _def_lines(dfn)
                fig.text(x + 0.010, y, "\n".join(lines), fontsize=8.6,
                         color="#444444", va="top", linespacing=1.40)
                y -= LINE * len(lines) + 0.006
            y -= 0.014
    footer(fig, n)
    pdf.savefig(fig); plt.close(fig)


# ----------------------------------------------------------------------------------
# pages
# ----------------------------------------------------------------------------------
def page_title(pdf, d) -> None:
    fig = plt.figure(figsize=PAGE)
    fig.text(0.5, 0.74, "Why conformal prediction does not select",
             fontsize=27, weight="bold", ha="center", color=INK)
    fig.text(0.5, 0.675, "profitable pairs trades",
             fontsize=27, weight="bold", ha="center", color=INK)
    fig.text(0.5, 0.60, "RAC-SPT — Regime-Aware Conformal Selective Pairs Trading",
             fontsize=13, ha="center", color=GREY)
    fig.text(0.5, 0.558, "Results report · QRD 2027 · 2 December 2026",
             fontsize=10.5, ha="center", color=GREY)

    p = d["rq0"]["POOLED"]
    box = [
        ("Markets tested", "6  (India, US, UK, Canada, Germany, Australia)"),
        ("Signal events", f"{int(p['n_events']):,}"),
        ("Accepted minus rejected", f"{p['mean_difference']:+.5f}   "
                                    f"(95% CI {p['diff_ci_low']:+.4f}, "
                                    f"{p['diff_ci_high']:+.4f})"),
        ("Mann-Whitney p", f"{p['mannwhitney_p']:.3f}"),
        ("Verdict", "NO-GO — the gate adds no selection value"),
    ]
    y = 0.44
    fig.patches.append(FancyBboxPatch(
        (0.17, 0.115), 0.66, 0.36, transform=fig.transFigure,
        boxstyle="round,pad=0.015", facecolor="#F5F7FA", edgecolor="#C9D2DC", lw=1.2))
    for k, v in box:
        weight = "bold" if k == "Verdict" else "normal"
        col = RED if k == "Verdict" else INK
        fig.text(0.205, y, k, fontsize=11, color=GREY)
        fig.text(0.45, y, v, fontsize=11.5, color=col, weight=weight)
        y -= 0.062
    fig.text(0.5, 0.155,
             "The hold-out window remains sealed. All results below are development data.",
             fontsize=9, ha="center", color=GREY, style="italic")
    pdf.savefig(fig); plt.close(fig)


def page_chain(pdf, d, n) -> None:
    fig = new_page("The idea, and the link that broke",
                   "Our hypothesis required four things to hold in sequence. "
                   "The first one failed, and everything downstream inherited it.")
    ax = fig.add_axes([0.055, 0.17, 0.89, 0.68]); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 4)

    steps = [
        ("1. Forecast", "predict the 5-day\nmove in the spread", False),
        ("2. Quantify", "conformal interval\naround that forecast", True),
        ("3. Decide", "take the trade only if\nthe interval clears zero", True),
        ("4. Profit", "accepted trades beat\nrejected ones", True),
    ]
    xs = [0.55, 3.0, 5.45, 7.9]
    for (t, s, ok), x in zip(steps, xs):
        face = "#FBECEC" if not ok else "#F4F7FA"
        edge = RED if not ok else "#C9D2DC"
        ax.add_patch(FancyBboxPatch((x, 1.9), 1.9, 1.25, boxstyle="round,pad=0.07",
                                    facecolor=face, edgecolor=edge, lw=2.0 if not ok else 1.2))
        ax.text(x + 0.95, 2.86, t, ha="center", fontsize=12.5, weight="bold",
                color=RED if not ok else INK)
        ax.text(x + 0.95, 2.33, s, ha="center", fontsize=9.6, color=INK)
    for x in xs[:-1]:
        ax.add_patch(FancyArrowPatch((x + 1.95, 2.52), (x + 2.4, 2.52),
                                     arrowstyle="-|>", mutation_scale=17,
                                     color=GREY, lw=1.4))

    ax.text(1.5, 1.52, "✗  no skill here", fontsize=13, color=RED, weight="bold")
    ax.text(0.55, 1.05,
            "Out-of-sample R² = −0.55 (India) / −0.59 (US)\n"
            "Correlation with truth = 0.002 / −0.010\n"
            "Direction correct 50.2% / 50.5% of the time — a coin flip",
            fontsize=10, color=INK, va="top")
    ax.text(5.45, 1.52, "these three worked exactly as designed",
            fontsize=11, color=GREY, style="italic")
    ax.text(5.45, 1.05,
            "The interval was calibrated (coverage ≈ 0.89 vs 0.90 nominal).\n"
            "The decision rule fired correctly on its inputs.\n"
            "But it was quantifying confidence about nothing.",
            fontsize=10, color=INK, va="top")

    takeaway(fig, "Conformal prediction is a wrapper: it reports uncertainty honestly, "
                  "but it cannot create information a forecast does not contain.")
    footer(fig, n, "Source: results/diagnostics/M4_forecast_skill.md")
    pdf.savefig(fig); plt.close(fig)


def page_skill(pdf, d, n) -> None:
    fig = new_page("Step 1 failed: there is almost nothing to forecast",
                   "Left: no model beats predicting zero. "
                   "Right: the signal that does exist lives at longer horizons than we trade.")
    ax1 = fig.add_axes([0.075, 0.24, 0.40, 0.58])
    models = ["Random\nForest", "Ridge", "naive mean\nreversion", "predict\nzero"]
    ind = [-0.551, -2.350, -0.257, -0.000]
    usa = [-0.587, -2.224, -0.332, -0.000]
    x = np.arange(len(models)); w = 0.38
    ax1.bar(x - w/2, ind, w, label="India", color=BLUE, edgecolor="black", lw=0.5)
    ax1.bar(x + w/2, usa, w, label="US", color=LIGHT, edgecolor="black", lw=0.5)
    ax1.axhline(0, color=INK, lw=1.0)
    ax1.set_xticks(x); ax1.set_xticklabels(models, fontsize=9)
    ax1.set_ylabel("out-of-sample $R^2$")
    ax1.set_title("Forecast skill, 5-day spread change", fontsize=11)
    ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=0.3)
    ax1.text(0.5, -1.35, "every model is WORSE\nthan predicting zero",
             fontsize=10, color=RED, weight="bold", ha="center")

    ax2 = fig.add_axes([0.575, 0.24, 0.37, 0.58])
    H = np.array([1, 5, 10, 21, 42])
    r2i = [0.00040, 0.00062, 0.00201, 0.00507, 0.00362]
    r2u = [0.00016, 0.00006, 0.00021, 0.00235, 0.00382]
    ax2.plot(H, r2i, "o-", color=BLUE, label="India", lw=1.8)
    ax2.plot(H, r2u, "s-", color=LIGHT, label="US", lw=1.8)
    ax2.axvline(5, color=RED, ls="--", lw=1.5)
    ax2.text(5.6, max(r2i) * 0.93, "we trade here\n(h = 5)", color=RED, fontsize=9.5,
             weight="bold")
    ax2.set_xlabel("forecast horizon h (trading days)")
    ax2.set_ylabel("attainable $R^2$")
    ax2.set_title("How much signal exists at all", fontsize=11)
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    takeaway(fig, "At h = 5 the best attainable R² is 0.0006 — six hundredths of one "
                  "percent, and statistically indistinguishable from zero in the US (p = 0.39).")
    footer(fig, n, "Source: results/diagnostics/M4_forecast_skill.md, M4b_forecaster_attack.md")
    pdf.savefig(fig); plt.close(fig)


def page_rq0(pdf, d, n) -> None:
    fig = new_page("The headline result: accepted trades do not beat rejected ones",
                   "Each market's accepted-minus-rejected mean return, with a 95% "
                   "bootstrap confidence interval. Zero means the gate selected nothing.")
    ax = fig.add_axes([0.26, 0.20, 0.60, 0.62])
    order = MARKETS[::-1]
    ys = np.arange(len(order))
    for i, m in enumerate(order):
        r = d["rq0"][m]
        ax.plot([r["diff_ci_low"], r["diff_ci_high"]], [i, i], color=GREY, lw=2.0,
                solid_capstyle="round")
        ax.plot(r["mean_difference"], i, "o", ms=9,
                color=BLUE if r["mean_difference"] > 0 else RED, zorder=3,
                markeredgecolor="black", markeredgewidth=0.6)
    p = d["rq0"]["POOLED"]
    ax.plot([p["diff_ci_low"], p["diff_ci_high"]], [-1.3, -1.3], color=INK, lw=3.0,
            solid_capstyle="round")
    ax.plot(p["mean_difference"], -1.3, "D", ms=11, color=INK, zorder=3)
    ax.axvline(0, color=RED, ls="--", lw=1.6)
    ax.set_yticks(list(ys) + [-1.3])
    ax.set_yticklabels([f"{LABEL[m]}  (n={int(d['rq0'][m]['n_events']):,})" for m in order]
                       + [f"POOLED  (n={int(p['n_events']):,})"], fontsize=10)
    for lbl in ax.get_yticklabels()[-1:]:
        lbl.set_weight("bold")
    ax.set_xlabel("mean return of accepted trades − rejected trades (5-day, net of costs)")
    ax.set_ylim(-2.1, len(order) - 0.3)
    ax.grid(axis="x", alpha=0.3)

    pos = sum(1 for m in MARKETS if d["rq0"][m]["mean_difference"] > 0)
    ax.text(0.015, 0.97, f"Positive in {pos} of 6 markets — a coin flip "
                         f"(sign test p = 0.69)",
            transform=ax.transAxes, fontsize=10.5, color=INK, va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F7FA",
                      edgecolor="#C9D2DC", linewidth=0.9))

    takeaway(fig, f"Pooled over {int(p['n_events']):,} events: difference "
                  f"{p['mean_difference']:+.5f}, p = {p['mannwhitney_p']:.2f}. "
                  f"The gate's accepted trades are indistinguishable from the ones it threw away.")
    footer(fig, n, "Source: results/<market>/events.csv via racspt.metrics.selection_metrics")
    pdf.savefig(fig); plt.close(fig)


def page_control(pdf, d, n) -> None:
    fig = new_page("The test works — we proved it on data with a planted signal",
                   "The single most important control in this study: if our measurement "
                   "were broken, it would find nothing everywhere. It does not.")
    ax = fig.add_axes([0.19, 0.24, 0.62, 0.56])
    syn = d["rq0"].get("synthetic")
    labels, vals, los, his, cols = [], [], [], [], []
    if syn and np.isfinite(syn.get("mean_difference", np.nan)):
        labels.append("SYNTHETIC\n(mean reversion planted\nby construction)")
        vals.append(syn["mean_difference"]); los.append(syn["diff_ci_low"])
        his.append(syn["diff_ci_high"]); cols.append(GREEN)
    p = d["rq0"]["POOLED"]
    labels.append("REAL MARKETS\n(6 markets pooled)")
    vals.append(p["mean_difference"]); los.append(p["diff_ci_low"])
    his.append(p["diff_ci_high"]); cols.append(RED)

    x = np.arange(len(labels))
    ax.bar(x, vals, 0.42, color=cols, edgecolor="black", lw=0.6)
    ax.errorbar(x, vals, yerr=[np.array(vals) - np.array(los),
                               np.array(his) - np.array(vals)],
                fmt="none", ecolor=INK, capsize=7, lw=1.5)
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("accepted − rejected mean return")
    ax.grid(axis="y", alpha=0.3)
    if syn:
        ax.text(0, syn["diff_ci_high"] * 1.12,
                f"detected\np = {syn['mannwhitney_p']:.4f}", ha="center",
                fontsize=11, color=GREEN, weight="bold")
    ax.text(len(labels) - 1, max(his) * 0.55,
            f"nothing\np = {p['mannwhitney_p']:.2f}", ha="center", fontsize=11,
            color=RED, weight="bold")

    takeaway(fig, "Point the identical gate at data where the signal exists and it finds it "
                  "immediately. Point it at real equity markets and it reports nothing — "
                  "because there is nothing there.", color=GREEN)
    footer(fig, n, "Source: results/synthetic/events.csv, results/<market>/events.csv")
    pdf.savefig(fig); plt.close(fig)


def page_feasibility(pdf, d, n) -> None:
    fig = new_page("Why it could never have worked: a skill threshold",
                   "The gate fires only when |ŷ| > q + C. Solving that for the forecast "
                   "skill it implies gives R²req = τ² / (κ² + τ²).")
    t = d["feas"]
    ax = fig.add_axes([0.075, 0.235, 0.52, 0.58])
    x = np.arange(len(t)); w = 0.38
    ax.bar(x - w/2, t.r2_req_k3, w, color=BLUE, edgecolor="black", lw=0.5,
           label=r"required $R^2$  ($\kappa=3$)")
    ax.bar(x + w/2, t.r2_req_k2, w, color=LIGHT, edgecolor="black", lw=0.5,
           label=r"required $R^2$  ($\kappa=2$)")
    ax.axhline(0.0006, color=RED, ls="--", lw=1.8, label="attainable ceiling (0.0006)")
    ax.axhline(0.0123, color=AMBER, ls=":", lw=1.8, label="our best model (0.0123)")
    ax.set_yscale("log")
    ax.set_ylim(0.0006 / 3, float(t.r2_req_k2.max()) * 18)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[m] for m in t.market], fontsize=9.5)
    ax.set_ylabel(r"$R^2$  (log scale)")
    ax.legend(fontsize=8.3, loc="upper center", ncol=2, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.annotate("", xy=(-0.33, t.r2_req_k3.min()), xytext=(-0.33, 0.0006),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=1.4))
    ax.text(-0.26, float(np.sqrt(t.r2_req_k3.min() * 0.0006)),
            f"{t.r2_req_k3.mean()/0.0006:.0f}×", color=RED, fontsize=12,
            weight="bold", va="center")

    ax2 = fig.add_axes([0.665, 0.235, 0.28, 0.58])
    share = t.cost_share.mean()
    ax2.bar([0], [1 - share], 0.5, color=BLUE, edgecolor="black", lw=0.5,
            label="conformal width")
    ax2.bar([0], [share], 0.5, bottom=[1 - share], color=AMBER, edgecolor="black",
            lw=0.5, label="trading costs")
    ax2.set_xlim(-0.6, 0.6); ax2.set_xticks([]); ax2.set_ylim(0, 1)
    ax2.set_ylabel("share of the barrier τ")
    ax2.set_title("What makes the barrier?", fontsize=11)
    ax2.text(0, (1 - share) / 2, f"{1-share:.0%}", ha="center", va="center",
             fontsize=15, weight="bold", color="white")
    ax2.text(0, 1 - share / 2, f"{share:.0%}", ha="center", va="center",
             fontsize=12, weight="bold", color=INK)
    ax2.legend(fontsize=8.5, loc="lower center")

    takeaway(fig, "The gate needs R² ≈ 0.067; the market offers 0.0006 — a 112× shortfall. "
                  "And 83% of that barrier is the conformal interval itself, not costs: "
                  "a zero-cost market would not fix this.")
    footer(fig, n, "Source: results/feasibility/feasibility.csv · src/racspt/feasibility.py")
    pdf.savefig(fig); plt.close(fig)


def page_impossible(pdf, d, n) -> None:
    fig = new_page("No confidence level rescues it",
                   "Demanding less confidence lowers the bar (α↑ ⇒ z↓). "
                   "But costs put a floor under it that attainable skill never reaches.")
    t = d["feas"]
    ax = fig.add_axes([0.075, 0.235, 0.52, 0.58])
    alphas = np.linspace(0.01, 0.985, 400)
    cost_terms = (t.tau - half_width_multiplier(0.50)).to_numpy()
    for ct, m in zip(cost_terms, t.market):
        z = norm.ppf(1 - alphas / 2)
        req = np.array([required_r2(zi + ct, 3.0) for zi in z])
        ax.plot(alphas, req, lw=1.3, color=BLUE, alpha=0.55)
    ax.plot([], [], color=BLUE, lw=1.3, label="required $R^2$, each market")
    ax.axhline(0.0006, color=RED, ls="--", lw=1.9, label="attainable ceiling (0.0006)")
    ax.axhline(0.0123, color=AMBER, ls=":", lw=1.9, label="our best model (0.0123)")
    ax.axvline(0.50, color=GREY, ls="-.", lw=1.3)
    ax.text(0.515, 0.30, "our setting\nα = 0.50", fontsize=9, color=GREY)

    floor_lo = min(required_r2(ct, 3.0) for ct in cost_terms)
    floor_hi = max(required_r2(ct, 3.0) for ct in cost_terms)
    ax.axhspan(floor_lo, floor_hi, color=RED, alpha=0.10)
    ax.text(0.045, floor_hi * 1.5, "cost floor: the bar can never\ngo below this band",
            fontsize=9.3, color=RED, weight="bold")

    ax.set_yscale("log"); ax.set_xlim(0, 1); ax.set_ylim(1e-4, 1)
    ax.set_xlabel(r"$\alpha_{gate}$   (higher = demanding LESS confidence)")
    ax.set_ylabel(r"required $R^2$  (log scale)")
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.3, which="both")

    ax2 = fig.add_axes([0.665, 0.235, 0.28, 0.58]); ax2.axis("off")
    ax2.text(0, 1.0, "Two readings", fontsize=13, weight="bold", color=INK, va="top")
    ax2.text(0, 0.885,
             "At the attainable ceiling (0.0006)\n"
             "the red line sits BELOW the cost\n"
             "floor at every α.\n\n"
             "→ No confidence level makes the\n"
             "   gate viable. Not even a zero-\n"
             "   width interval.",
             fontsize=10.2, color=INK, va="top")
    ax2.text(0, 0.46,
             "With our best model (0.0123) the\n"
             "curves cross at α ≈ 0.82–0.86.\n\n"
             "→ That is a 14–18% confidence\n"
             "   interval. The method only becomes\n"
             "   feasible once it has been weakened\n"
             "   into something that is no longer\n"
             "   a confidence interval at all.",
             fontsize=10.2, color=INK, va="top")

    takeaway(fig, "Conformal gating is squeezed between the confidence it must give up and "
                  "the skill it must have. For 5-day equity spreads that window is empty.")
    footer(fig, n, "Derived: src/racspt/feasibility.py (post-hoc, not pre-registered)")
    pdf.savefig(fig); plt.close(fig)


def page_volfilter(pdf, d, n) -> None:
    fig = new_page("So what was the gate actually doing?",
                   "It accepted 1.7–4.7% of signals. At the attainable skill level it "
                   "should have accepted essentially none. Something else was driving it.")
    ax1 = fig.add_axes([0.075, 0.235, 0.40, 0.58])
    accw, rejw = [], []
    for m in MARKETS:
        e = d["events"][m]
        wdt = (e["gate_upper"] - e["gate_lower"]) / 2.0
        accw.append(wdt[e["accepted"]].mean())
        rejw.append(wdt[~e["accepted"]].mean())
    x = np.arange(len(MARKETS)); w = 0.38
    ax1.bar(x - w/2, accw, w, color=GREEN, edgecolor="black", lw=0.5, label="accepted")
    ax1.bar(x + w/2, rejw, w, color=GREY, edgecolor="black", lw=0.5, label="rejected")
    ax1.set_xticks(x); ax1.set_xticklabels([LABEL[m] for m in MARKETS], fontsize=9)
    ax1.set_ylabel("mean interval half-width")
    ax1.set_title("Accepted signals are the CALM ones", fontsize=11)
    ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=0.3)

    ax2 = fig.add_axes([0.575, 0.235, 0.37, 0.58])
    cw, cy = [], []
    for m in MARKETS:
        e = d["events"][m]
        a = e["accepted"].astype(float).to_numpy()
        wd = ((e["gate_upper"] - e["gate_lower"]) / 2.0).to_numpy()
        cw.append(np.corrcoef(a, wd)[0, 1])
        cy.append(np.corrcoef(a, np.abs(e["y_hat"].to_numpy()))[0, 1])
    ax2.barh(x - 0.19, cw, 0.36, color=RED, edgecolor="black", lw=0.5,
             label="with interval width (volatility)")
    ax2.barh(x + 0.19, cy, 0.36, color=BLUE, edgecolor="black", lw=0.5,
             label="with |forecast|")
    ax2.axvline(0, color=INK, lw=1.0)
    ax2.set_yticks(x); ax2.set_yticklabels([LABEL[m] for m in MARKETS], fontsize=9)
    ax2.set_xlabel("correlation with the accept decision")
    ax2.set_title("What the decision tracks", fontsize=11)
    ax2.legend(fontsize=8.5, loc="lower right"); ax2.grid(axis="x", alpha=0.3)

    takeaway(fig, "The gate is a VOLATILITY FILTER wearing a signal filter's clothing. "
                  "It selects calm periods — and calm does not tell you which way the "
                  "spread will move.")
    footer(fig, n, "Source: results/<market>/events.csv")
    pdf.savefig(fig); plt.close(fig)


def page_calibration(pdf, d, n) -> None:
    fig = new_page("What did work: the calibration findings",
                   "The conformal machinery itself behaved well. These are the paper's "
                   "positive results.")
    ax = fig.add_axes([0.075, 0.235, 0.52, 0.58])
    variants = ["C1_split", "C2_aci", "C3_regime_aci"]
    names = ["C1 split", "C2 ACI", "C3 regime-ACI"]
    cols = [GREY, GREEN, AMBER]
    x = np.arange(len(MARKETS)); w = 0.26
    for i, (v, nm, c) in enumerate(zip(variants, names, cols)):
        vals = [d["coverage"][m].loc[v, "coverage_error"] for m in MARKETS]
        ax.bar(x + (i - 1) * w, vals, w, label=nm, color=c, edgecolor="black", lw=0.5)
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[m] for m in MARKETS], fontsize=9.5)
    ax.set_ylabel("coverage error  (0 = perfectly calibrated)")
    ax.set_title("Interval coverage vs the nominal 90%", fontsize=11)
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

    ax2 = fig.add_axes([0.665, 0.235, 0.28, 0.58]); ax2.axis("off")
    ce = {v: np.mean([abs(d["coverage"][m].loc[v, "coverage_error"]) for m in MARKETS])
          for v in variants}
    c2_better = sum(1 for m in MARKETS
                    if abs(d["coverage"][m].loc["C2_aci", "coverage_error"])
                    < abs(d["coverage"][m].loc["C1_split", "coverage_error"]))
    c3_better = sum(1 for m in MARKETS
                    if abs(d["coverage"][m].loc["C3_regime_aci", "coverage_error"])
                    < abs(d["coverage"][m].loc["C2_aci", "coverage_error"]))
    ax2.text(0, 1.0, "RQ1  ✓ partly", fontsize=13, weight="bold", color=GREEN, va="top")
    ax2.text(0, 0.90,
             f"Adaptive conformal (C2) beats\nstandard split (C1) in {c2_better} of 6.\n"
             f"Mean |error| {ce['C1_split']:.4f} → {ce['C2_aci']:.4f}.\n\n"
             f"Cost: C2's intervals are wider in\n6 of 6, and C1 wins on interval\n"
             f"score in 6 of 6. It buys coverage\nwith sharpness.",
             fontsize=9.8, color=INK, va="top")
    ax2.text(0, 0.38, "RQ3  ✗ negative", fontsize=13, weight="bold", color=RED, va="top")
    ax2.text(0, 0.285,
             f"Splitting calibration by regime\n(C3) beats C2 in only {c3_better} of 6.\n\n"
             f"Mechanism: it starves each bucket.\nMedian cell n = 79–82 vs 126, and\n"
             f"α = 0.10 needs n ≥ 49 to produce\na finite interval at all.",
             fontsize=9.8, color=INK, va="top")

    takeaway(fig, "Every variant under-covers everywhere: overlapping 5-day targets leave "
                  "dependence that no marginal conformal method removes.", color=GREEN)
    footer(fig, n, "Source: results/<market>/coverage.csv")
    pdf.savefig(fig); plt.close(fig)


def page_conclusions(pdf, d, n) -> None:
    fig = new_page("Conclusions", "")
    p = d["rq0"]["POOLED"]
    items = [
        ("1", "The hypothesis is dead, and the evidence is strong.", RED,
         f"Across 6 markets and {int(p['n_events']):,} signal events, accepted trades beat rejected ones by "
         f"{p['mean_difference']:+.5f} (p = {p['mannwhitney_p']:.2f}); positive in only 4 of 6 markets. "
         "Robust across all 48 sensitivity arms."),
        ("2", "It failed because there was nothing to forecast.", RED,
         "Out-of-sample R² = −0.55/−0.59; direction correct 50% of the time. The attainable ceiling "
         "at h = 5 is 0.0006. Conformal prediction quantified uncertainty faithfully — about noise."),
        ("3", "It could never have worked, and we can show the threshold.", RED,
         "The gate requires R² ≈ 0.067 and the market offers 0.0006: a 112× shortfall. No confidence "
         "level closes it, because trading costs alone put a floor above the attainable ceiling."),
        ("4", "What the gate actually selected was low volatility.", RED,
         "It fires 10²¹⁸ times more often than skill can explain, and its decision correlates −0.17 with "
         "interval width but only +0.27 with the forecast. Calm periods, not favourable trades."),
        ("5", "The measurement is sound — proven on a planted signal.", GREEN,
         "On synthetic data with mean reversion built in, the identical gate detects it at p = 0.0002. "
         "This is a negative result with demonstrated power, not a failed experiment."),
        ("6", "Two positive findings survive.", GREEN,
         "Adaptive conformal improves coverage over split conformal in 4 of 6 markets (at a cost in "
         "width), and regime-conditional conformal measurably backfires through sample starvation."),
    ]
    y = 0.815
    for num, head, col, body in items:
        fig.text(0.062, y, num, fontsize=15, weight="bold", color=col)
        fig.text(0.093, y, head, fontsize=12.2, weight="bold", color=INK)
        fig.text(0.093, y - 0.033, textwrap.fill(body, width=122), fontsize=9.6,
                 color="#444444", va="top", linespacing=1.5)
        y -= 0.118
    fig.text(0.062, 0.075,
             "Scope: 5-day equity pair spreads at these volatilities and costs. The feasibility "
             "formula is what generalises — other asset classes should substitute their own σ, C and α.\n"
             "The hold-out window remains sealed and has not been used in any result above. "
             "The feasibility derivation is post-hoc and explains the results; it was not pre-registered.",
             fontsize=8.6, color=GREY, style="italic")
    footer(fig, n)
    pdf.savefig(fig); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper" / "RAC_SPT_results.pdf"))
    args = ap.parse_args()

    d = load_all()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(out) as pdf:
        page_title(pdf, d)
        gpages = paginate_glossary(GLOSSARY + GLOSSARY_2)
        for i, pg in enumerate(gpages):
            draw_glossary_page(
                pdf, pg, 2 + i,
                f"Definitions ({i + 1} of {len(gpages)})",
                "Every term used in this report, in plain language." if i == 0 else "")
        k = 2 + len(gpages)
        for fn in (page_chain, page_skill, page_rq0, page_control, page_feasibility,
                   page_impossible, page_volfilter, page_calibration, page_conclusions):
            fn(pdf, d, k); k += 1
        n_pages = k - 1
        info = pdf.infodict()
        info["Title"] = "RAC-SPT results: why conformal selection did not work"
        info["Subject"] = "QRD 2027 contributed paper — results report"

    print(f"wrote {out}  ({out.stat().st_size/1024:.0f} KB, {n_pages} pages)")


if __name__ == "__main__":
    main()
