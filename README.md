# N2 and RAC-SPT

Both strategies use the same [20-stock panel and NIFTY 50 benchmark](data/drive_n2/) across 22 walk-forward windows from January 21, 2016 through December 15, 2026.

| Strategy | Signals | Trades | Net return | Sharpe | Review |
|---|---:|---:|---:|---:|---|
| [N2](results/N2/) | 76 | 3 | 0.140818% | 0.216 | [Trades](results/N2/main/n2_trades.csv) · [Metrics](results/N2/main/n2_verification.json) |
| [RAC-SPT v2](results/RAC-SPT/) | 75 | 4 | 0.059295% | 0.078 | [Trades](results/RAC-SPT/main/N2_trades_dated.csv) · [Report](results/RAC-SPT/report.pdf) |

N2 uses [settings selected after reviewing the evaluation results](results/N2/#configuration). RAC-SPT v2 uses its default settings. With only three and four trades, the returns provide limited evidence about relative performance.

## Run the strategies

Use Python 3.10 in a virtual environment. Install dependencies from the repository root with `python -m pip install -r requirements.txt`. Follow the [N2 instructions](results/N2/) or [RAC-SPT instructions](results/RAC-SPT/). Rerunning either strategy replaces its generated outputs.
