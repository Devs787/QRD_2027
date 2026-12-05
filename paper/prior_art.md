# Prior-art review (spec Section 1, Day-2 task)

Searched 2026-12-02. Every claim below comes from a source that was actually retrieved;
nothing here is from memory. Where a citation could not be confirmed it says so.

---

## 1. The headline problem: the gate itself is prior art

**Lekeufack, Angelopoulos et al., *Conformal Decision Theory*, arXiv:2310.05921 (2023).**

Its stock-trading example uses this decision rule:

> buy if the entire confidence set is above zero, short-sell if the entire set is below
> zero, and do nothing if zero is in the set.

RAC-SPT's eq. 16 (spec 5.7) is:

> long if `L_t > C`, short if `U_t < -C`, else abstain.

**These are the same rule.** The only structural difference is the threshold: zero for
Lekeufack, the transaction-cost buffer `C = (2*c_leg + c_slip)*(1+|beta|)` for RAC-SPT.
The spec's candidate novelty sentence ("the first application of adaptive,
regime-conditional conformal intervals to gate and size pairs-trading spread trades")
survives only because of the qualifiers; "conformal intervals gate trades" does not.

Their setting also differs: single-asset directional trading at high frequency with **no
transaction costs**, calibrated so annualised loss stays under an investor threshold.
They provide a risk guarantee, not a regret bound.

Code: https://github.com/Jordylek/conformal-decision (`run_trading_example.py`).

## 2. The sizing step has already been tested, and it failed

**Ryan, *Conformal Kelly*, arXiv:2608.01494 (q-fin.PM, Aug 2026).** Later retitled
*When Marginal Coverage Transfers and the Economics Do Not: A Pre-Registered Study of
Conformal Interval Widths as Position-Sizing Scales*.

Uses the conformal interval's half-width as the volatility scale `sigma` in a capped
fractional-Kelly rule, on a 75% interval for 21-day returns across eight US ETFs.
Pre-registered. Its registered conclusion:

> the conformal interval is well calibrated but the sizing map does not beat naive
> leverage out of sample on this window

Block-bootstrap intervals included zero for 11 of 13 contrasts.

**Why this matters to us:** RAC-SPT's A3 -> A4 step is exactly "size by interval width"
(`w_t = 1/(1 + u_t)`). A pre-registered study already reports that this does not add
economic value. We must cite it, and we should expect A4 ~= A3. That is not a problem for
the paper as long as the gate (A2/A3) and the regime conditioning (A5) are the claims, and
A4 is reported honestly as a replication of a negative result.

## 3. A methodological critique that lands directly on us

**Selective Prediction Intervals: Jointly Learning to Predict, Bound, and Abstain,
arXiv:2611.06158 (Nov 2026).** Reported finding:

> abstention breaks the exchangeability that split-conformal calibration relies on

and it proposes calibrating **conditional on acceptance** as the fix.

RAC-SPT calibrates on residuals from *all* days but trades only the accepted subset, so
the accepted set has no finite-sample coverage guarantee. This is a reviewer attack we
should pre-empt in the limitations section rather than discover in review. It does not
invalidate anything we measure -- we report coverage empirically, as spec Section 1 already
commits to -- but we must say it in the text.

## 4. Architecturally close, different asset setting

**When Alpha Breaks: Two-Level Uncertainty for Safe Deployment of Cross-Sectional Stock
Rankers, arXiv:2603.13252 (2026).** Has a strategy-level regime gate `G(t)` deciding
whether to deploy at all, plus a position-level cap that cuts exposure for the most
uncertain tail. That is the same two-level architecture as RAC-SPT (regime multiplier
`r(g_t)` plus uncertainty sizing), applied to cross-sectional rankers rather than
cointegrated pairs.

## 5. Closest work on pair spreads, and it is not conformal

**Frontiers in Applied Mathematics and Statistics, 10.3389/fams.2026.1749337 (30 Jan
2026).** Cointegrated crypto pairs (BNB, ETH, LTC, XRP, USDT); forecasts the spread with
DNN/LSTM and uses **99% prediction intervals**; selects pairs on mean-reversion
properties; reports mean PIW 0.0772 (min 0.0232, max 0.3094). It states the intervals are
*consistent with* time-series conformal methods but the method is **not conformal**, and
it flags that CP assumes independence of intervals over time.

So: prediction intervals on pair spreads exist, conformal calibration of them does not,
and nobody uses them as a cost-aware trade gate.

## 6. Verified / unverified citations

| Spec ref | Status |
|---|---|
| 9. Lekeufack et al. 2023, arXiv:2310.05921 | **confirmed**, and it is our closest prior art |
| 10. "FinAbstain (2026)", arXiv:2607.24875 | **confirmed to exist.** Actual title: *FinAbstain: Uncertainty-Calibrated Multimodal RAG for Selective Financial Forecasting*; authors Dorothy Torres, Wei Cheng, Henan Huang; cs.LG, late July 2026. It is a **multimodal RAG** system answering 72% of cases, not a trading strategy. Much less threatening to our novelty than the spec assumed. Its own caveats: conformal validity may degrade under temporal dependence, and simulated results cannot establish economic benefit. |
| 11. Kaya & Nguyen 2025, *Conformal Prediction for Reliable Stock Selections*, PMLR 266:781-783 | **confirmed** (found by the user on Google after my web search returned nothing -- see note below). **Ipek Kaya and Khuong An Nguyen**, Royal Holloway, University of London. A 3-page **extended abstract / poster** at COPA 2025 (Fourteenth Symposium on Conformal and Probabilistic Prediction with Applications, 10-12 Sep 2025, Royal Holloway). PDF: https://proceedings.mlr.press/v266/kaya25a.html and https://khuong.uk/Papers/Conformal_Prediction_Stock_Selection.pdf |
| 12. *Conformal Predictive Portfolio Selection*, arXiv:2410.16333 | **confirmed.** **Single author: Masahiro Kato** (Mizuho-DL Financial Technology), submitted 19 Oct 2024, revised 13 Feb 2025. Cite as one author, not "et al." |

**Not in the spec and must be added: Ryan arXiv:2608.01494, arXiv:2611.06158,
arXiv:2603.13252, and the Frontiers crypto-pairs paper.**

---

## Revised novelty sentence

The spec's candidate sentence claims too much. Honest version:

> Conformal interval gating of trading decisions is established (Lekeufack et al., 2023,
> which abstains when the interval contains zero), and interval-width position sizing has
> been tested and found not to add economic value out of sample (Ryan, 2026). We
> contribute the first application of this gate to **cointegrated pair spreads**, where
> the threshold is not zero but an economically motivated transaction-cost buffer
> `(2*c_leg + c_slip)*(1 + |beta|)` derived from the hedge ratio; the first
> **regime-conditional (Mondrian) adaptive calibration** of such a gate, with a separate
> adaptive level per filtered HMM regime and a documented pooled fallback; and the first
> evaluation of a conformal trading gate against a **random-abstention placebo** matched
> on rejection rate, walk-forward with costs on both an Indian and a US equity universe.

What we must **stop** claiming:
* "first to gate trades with conformal intervals" -- Lekeufack 2023 does this.
* that interval-width sizing adds value -- Ryan 2026 pre-registered the opposite.
* any conditional coverage guarantee on accepted trades -- arXiv:2611.06158 explains why
  abstention breaks the exchangeability that would be needed.

## What Kaya & Nguyen actually do, and why it is not a threat

They benchmark classical and deep-learning models for **US stock selection** (following Fu
et al. 2018), wrap them in conformal prediction to get calibrated **prediction sets**
(classification-style, not intervals), and rank stocks by a **return-to-volatility
ratio**. Reported result: across all models CP achieves empirical coverage closely
matching nominal, with most prediction sets being singletons.

Distinct from RAC-SPT on every axis that matters: cross-sectional **stock selection**,
not a per-trade execution gate; **prediction sets** over a classification target, not
intervals on a continuous spread change; **no abstention rule, no transaction costs, no
regime conditioning, no pairs**. It is a 3-page poster abstract, so it is a "related work"
citation, not prior art that constrains our claim.

## A note on search reliability

My web search for this paper returned **nothing**, twice, including a query with the exact
title and both author surnames. The user found it immediately on Google. Lesson for the
remaining literature work: a null result from my searches is **weak evidence of absence**.
This is now the second reason the spec's demand for a proper Scopus / IEEE Xplore search
stands -- my "no one has combined pairs trading with conformal gating" finding in Section 5
above carries the same caveat and should be re-run in a real database before the novelty
sentence goes into the paper.

## Still to do
* Read Lekeufack Section on the trading example in full, and Ryan's results section, before
  writing related work.
* Run the formal database search (Scopus / IEEE Xplore) that the spec asks for; the above
  is web search only, so absence of a result is weaker evidence than a database null.
