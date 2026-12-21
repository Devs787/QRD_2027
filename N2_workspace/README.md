# N2 full-period reconstruction

Open index.html. The full run is in rerun/. The saved/ snapshot predates the date and model corrections. The paper and its transcribed comparison values are under reference/. Only report.py reads the reference targets. No results were fitted to those targets.

## Reproduce from this folder

Use Python 3.10 with environment.txt or the existing project environment. Change the Python path for a standalone installation.

```bash
../.venv/bin/python scripts/prepare_n2.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src ../.venv/bin/python scripts/run_n2_paper.py --config run.yaml > rerun/log.txt 2>&1
python3 report.py
```

## Data provenance

The existing adjusted close files end on 27 November 2026. n2_extension.csv contains Yahoo Finance adjusted closes retrieved through yfinance from 27 November through 15 December inclusive, for all 20 symbols and ^NSEI. The overlap is checked before appending 12 sessions. n2_first_index.csv contains the 1 January 2014 benchmark close from [Moneycontrol's daily report](https://www.moneycontrol.com/news/business/markets/sensex-ends-flat1st-day2014-midcap-smallcap-shine-1364953.html). The equity file already included that day. No equity rows were fabricated. The benchmark is forward-filled for missing sessions on the stock calendar. The original paper does not supply a row-level price file, adjustment convention or checksums.

## Reported settings

The 20 stocks in Section IV and NIFTY 50 span 1 January 2014 through 15 December 2026. The first trading date is 21 January 2016. Formation and trading lengths are 504 and 126 sessions. The last window has 45 sessions. There are 10 capital slots with idle cash earning zero, same-close fills, 10 bp per side, a five-day maximum hold, absolute z stop at four, half exposure in Bear, 60% coverage and five-day ACI delay. Shadow selection requires three trades averaging at least 22 bp. The forecast target is the unscaled spread change from Equation 8.

## Assumptions that require the authors' implementation to confirm

- run.yaml records the inherited screening thresholds, pair order, top K, 20-day shadow holding limit, five-day forecast horizon, feature lookbacks, seed, training split, tree settings and calibration parameters. The paper does not fully specify these. Shadow profitability uses net returns.
- The three-state filtered Gaussian HMM uses index return, log volatility and rolling mean return. ACI updates the forecast-origin regime's alpha using a shared pair score history. The log records convergence warnings. The paper does not specify the exact classifier or regime update scheme.
- Entry and profit-taking z thresholds, size floor and reference width quantile are inherited assumptions. The 2 bp margin applies to entry only. Costs are converted to spread units using 1 + absolute hedge ratio. Daily P&L uses changes in the gross-exposure-normalized log spread. Positions close at window end. No final-day entries. Bootstrap uses 1,000 moving-block draws of 21 sessions with the configured seed.
- Window IDs start at zero. windows.csv lists dates, screening counts and pairs. signals.csv gives conservative bounds in raw spread units and edge in normalized basis points. daily.csv contains decimal returns. The report compares rounded summary values, counts both CI endpoints separately and lists individual trades separately.
- The first screening gap is 124 versus 127 initial cointegration passes. Reconciliation requires the original price snapshot, Engle–Granger direction and lag settings, pair-ranking rules, fitted model configuration and dated trade ledger.

## Equation replay

Run `../.venv/bin/python verify_math.py` from this folder. The replay uses rerun/equations.csv to check the formation OLS coefficients, spreads, rolling z-scores, future changes, interval arithmetic, delayed ACI updates, entries, position sizes, exits and daily returns. It takes the fitted model predictions and regime labels as inputs. The latest run orders the two quantiles consistently during calibration and prediction.

The paper audit assumes Table VII reports unscaled net basis points, each trade receives its reported size divided by ten slots, and the daily simple returns sum to those contributions. Under these assumptions even rounding the printed sizes and basis points upwards cannot reconcile Tables VII and VIII. The compounded return is bounded above by exp(sum of daily returns) minus one. Different allocation, leverage or net-bp definitions could change this comparison. The original daily ledger is needed to resolve it.
