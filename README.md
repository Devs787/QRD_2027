# N2 and RAC-SPT backtests

[Research paper](reference/N2_IEEE-6.pdf) · [RAC-SPT report](results/RAC-SPT/report.pdf) · [N2 comparison with the paper](results/N2/experiments/joint/paper_comparison.csv)

The December 20–21, 2026 implementations share a 20-stock panel and the NIFTY 50 benchmark. Both cover 22 walk-forward windows from January 21, 2016 through December 15, 2026.

| Implementation | Signals | Trades | Net return | Sharpe | Results |
|---|---:|---:|---:|---:|---|
| [N2 research configuration](results/N2/) | 76 | 3 | 0.140818% | 0.216 | [Trades](results/N2/main/n2_trades.csv) · [Metrics](results/N2/main/n2_verification.json) |
| [RAC-SPT v2 defaults](results/RAC-SPT/) | 75 | 4 | 0.059295% | 0.078 | [Trades](results/RAC-SPT/main/N2_trades_dated.csv) · [Metrics](results/RAC-SPT/main/results_rac_spt_v2/step9_performance.csv) |

N2 uses a configuration selected after comparing experiments with the published results. The three trades approximate the paper's results. Exact independent replication remains unconfirmed. Both runs have too few trades to establish a reliable performance advantage.

## Reproduce the results

Use Python 3.10 in a virtual environment. From the repository root, install dependencies and follow the [N2 instructions](results/N2/) or [RAC-SPT instructions](results/RAC-SPT/). Reruns replace generated outputs.

```bash
python -m pip install -r requirements.txt
```

The [shared data](data/drive_n2/) includes the price panel, window dates and pair candidates. [Earlier snapshots](data/raw/) support the December 20 reconstruction and the independent input check. The [paper targets](reference/targets.json) support comparisons after backtesting.
