# Reproducing the India vs US results

Every number in the India vs US report can be regenerated from the files and commands below.
Nothing here needs a network connection except step 1 (the one-time price download).

## 0. Code provenance

| Result set | Produced by | Where |
|---|---|---|
| Frozen India/US walk-forward + hold-out (`results/holdout/<market>/`) | commit `cfbc1dea96f806bba3c4c1d07ed773d5046392ef`, tag `v1.0-frozen` | repository `Devs787/QRD-2027-RAC-ACI-` (local copy `~/QRD/RAC-ACI-working`) |
| Comparison tables/figures, 20-stock run, cost/execution audit, statistics | this repository (`QRD_2027`, branch `main`) | `scripts/make_market_comparison.py`, `scripts/make_subset_universe.py`, `scripts/make_cost_configs.py`, `scripts/audit_analysis.py` |

The frozen commit is **not** in this repository's history (QRD_2027 was started from a copy).
Equivalence of the current code with the frozen code on this data is checked directly: the
audit scenario `xslip` re-runs the full India and US walk-forwards with today's code and
reproduces **every frozen trade** (same pair, dates, side and weight); each trade differs
only by the explicitly added slippage (`results/audit_india_us/analysis_v2/cost_validation.csv`).

## 1. Environment

- Python 3.10.12; exact package versions pinned in `requirements.txt` (do not upgrade:
  a statsmodels change moves cointegration p-values).
- `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- Random seed: `seed: 42` in every config (pair ranking is deterministic; the seed drives
  the HMM initialisation, the placebo gates and every bootstrap).

## 2. Data (Yahoo Finance via yfinance, daily, auto-adjusted close)

Download once with `scripts/download_data.py` (configs `configs/india.yaml`, `configs/us.yaml`),
then never re-download mid-project: Yahoo restates history. The exact bytes used:

| File | SHA-256 |
|---|---|
| `data/raw/india.csv` | `d1a1ea9d41265bdcaeb449c00bc6cd0309658307e238c8fbbb77293711a23a19` |
| `data/raw/india_index.csv` | `7584f87dcb1b6b5b6e8e68c4fe58fde50febb607086058baf488b5ea2721204d` |
| `data/raw/us.csv` | `7d45d1bbf1ac1c4d5beb9fd6940e8dcb2317f92b129cb3e7222e532065f6f07c` |
| `data/raw/us_index.csv` | `dd45df4bd291b5910f1b0088b8d8a1566111e75e472dcb340d96d6ac293ab6ef` |

Check with `sha256sum data/raw/{india,india_index,us,us_index}.csv`. A re-download will
almost certainly NOT match these hashes (Yahoo revises adjusted prices); results from a
new download are a replication, not a reproduction.

## 3. Commands, in order

```bash
source .venv/bin/activate
pytest && python scripts/check_foundation.py          # invariants: no look-ahead, determinism

# (a) frozen walk-forward + hold-out -- run from the v1.0-frozen checkout only
python scripts/run_holdout.py --markets india us     # refuses unless HEAD is tagged v1.0-frozen
python scripts/evaluate_holdout.py

# (b) India vs US comparison tables + figures (read-only on (a))
python scripts/make_market_comparison.py

# (c) 20-stock exploratory run
python scripts/make_subset_universe.py --market india --tag top20 --tickers HDFCBANK.NS ICICIBANK.NS SBIN.NS KOTAKBANK.NS AXISBANK.NS TCS.NS INFY.NS HCLTECH.NS RELIANCE.NS ONGC.NS NTPC.NS HINDUNILVR.NS ITC.NS NESTLEIND.NS SUNPHARMA.NS CIPLA.NS MARUTI.NS 'M&M.NS' TATASTEEL.NS LT.NS
python scripts/make_subset_universe.py --market us --tag top20 --tickers JPM BAC WFC C GS MSFT AAPL ORCL XOM CVX DUK PG KO PEP JNJ PFE GM TSLA CAT GE
for m in india us; do
  python scripts/pairs_report.py --config configs/${m}_top20.yaml
  python scripts/run_walkforward.py --config configs/${m}_top20.yaml --out results/top20/$m
done
python scripts/make_market_comparison.py --runs results/top20 --pairs-suffix _top20 \
    --out results/report/india_vs_us_top20 --fig paper/figures/compare_top20 --label "20 stocks"

# (c2) 20-stock realistic-cost audit + statistics (configs/audit_top20.yaml)
python scripts/make_cost_configs.py --audit configs/audit_top20.yaml | bash
python scripts/audit_analysis.py --audit configs/audit_top20.yaml --n-boot 2000
python scripts/make_supplementary.py --top20     # 20-stock-only package

# (d) execution-timing and realistic-cost audit (scenarios in configs/audit_india_us.yaml)
python scripts/make_cost_configs.py | bash            # one walk-forward per market x scenario

# (e) robustness: exit threshold, time stop, formation length
python scripts/run_sensitivity.py --config configs/india.yaml --only z_exit max_hold --out results/audit_india_us/robust/india_exit_hold
python scripts/run_sensitivity.py --config configs/us.yaml    --only z_exit max_hold --out results/audit_india_us/robust/us_exit_hold
for n in india_form252 india_form756 us_form252 us_form756; do
  python scripts/pairs_report.py --config configs/audit/$n.yaml
  python scripts/run_walkforward.py --config configs/audit/$n.yaml --out results/audit_india_us/robust/$n
done

# (e2) US survivorship check: only the 87 names that were S&P 500 members on 2014-01-02
#      (configs/us_m2014.yaml, built with make_subset_universe.py --tag m2014)
python scripts/pairs_report.py --config configs/us_m2014.yaml
python scripts/run_walkforward.py --config configs/us_m2014.yaml --out results/audit_india_us/survivorship/us_m2014

# (e3) 30-year US cost study, corrected code (out_dir in configs/history_audit.yaml = step5_costs_v2)
for s in xlo xbase xhi; do for u in us_30y us_30y_pit; do
  python scripts/run_walkforward.py --config configs/${u}_$s.yaml --out results/research_30y/step5_costs_v2/${u}_$s
done; done
python scripts/cost_sensitivity.py

# India F&O availability: NSE lot file results/report/india_vs_us_v2/nse_fo_mktlots_2026-12-07.csv
# (from https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv), joined into universe_india.csv

# (f) statistics, benchmarks, regimes, pairs, ACI, sizing/risk, cost validation
python scripts/audit_analysis.py
```

## 4. What each output folder holds

| Folder | Contents |
|---|---|
| `results/holdout/<market>/` | frozen run: returns.csv (daily, per strategy), trades.csv, events.csv, forecasts.csv, windows.csv, config, commit, data hashes |
| `results/pairs/<name>/W<nn>.csv` | every tested pair per window: correlation, cointegration stat/p/BH-q, beta, beta_cv, half-life, selected, reject_reason |
| `results/report/india_vs_us_v2/` | comparison tables (metrics, pairs, periods, universes) |
| `results/audit_india_us/costs_v2/<market>_<scenario>/` | explicit-cost runs |
| `results/audit_india_us/analysis_v2/` | statistics and audit tables |

`results/` and `data/` are git-ignored (large, regenerable). For a paper submission, attach
`results/report/`, `results/audit_india_us/analysis_v2/` and the configs as supplementary
material, and archive the code at the two commits above (e.g. a Zenodo DOI for the GitHub
release) so a reviewer can obtain the exact code without access to this machine.
