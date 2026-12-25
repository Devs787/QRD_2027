# Regime-Aware Conformal Selective Pairs Trading

[Current paper](manuscript/QRD2027.pdf) · [LaTeX](manuscript/QRD2027/main.tex) · [Source ZIP](manuscript/QRD2027.zip)

**Joint N2 is the primary manuscript experiment.** Follow the [N2 instructions](results/N2/) with [n2_joint_diagnostic.yaml](configs/n2_joint_diagnostic.yaml) to reproduce the three trades in Table VII. RAC-SPT v2 is a supplementary four-trade comparison.

[Historical targets](reference/) belong to an earlier draft. For current results, see [full-precision metrics](results/N2/main/n2_verification.json) or the Equation run column in [comparison.csv](results/N2/main/comparison.csv).

## Experiments

Both strategies use the same [20-stock panel and NIFTY 50 benchmark](data/drive_n2/) across 22 walk-forward windows from January 21, 2016 through December 15, 2026.

| Strategy | Signals | Trades | Net return | Sharpe | Review |
|---|---:|---:|---:|---:|---|
| [N2](results/N2/) | 76 | 3 | 0.140818% | 0.216 | [Trades](results/N2/main/n2_trades.csv) · [Metrics](results/N2/main/n2_verification.json) |
| [RAC-SPT v2](results/RAC-SPT/) | 75 | 4 | 0.059295% | 0.078 | [Trades](results/RAC-SPT/main/N2_trades_dated.csv) · [Report](results/RAC-SPT/report.pdf) |

N2 uses [settings selected after reviewing the evaluation results](results/N2/#configuration). RAC-SPT v2 uses its default settings. With only three and four trades, the returns provide limited evidence about relative performance.

## Run the strategies

Use Python 3.10 in a virtual environment. Install dependencies from the repository root with `python -m pip install -r requirements.txt`. Follow the [N2 instructions](results/N2/) or [RAC-SPT instructions](results/RAC-SPT/). Rerunning either strategy replaces its generated outputs.
