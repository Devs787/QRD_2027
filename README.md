# Regime-Aware Conformal Selective Pairs Trading (RAC-SPT)

[Manuscript LaTeX](manuscript/main.tex) · [Manuscript Figures](manuscript/) · [Scripts](scripts/) · [Results](results/) · [Dataset](data/n2_dataset.csv)

**[`scripts/run.py`](scripts/run.py) is the canonical implementation for [`manuscript/main.tex`](manuscript/main.tex).** All evaluations use the [20-stock NSE panel and NIFTY 50 benchmark](data/n2_dataset.csv) (`3,195` trading days, January 1, 2014 – December 15, 2026) across `22` walk-forward windows, producing **`0.059%` net return (`0.078` Sharpe, `0.119%` MaxDD, `75` candidate signals, `4` executed trades, `56.9% -> 59.0%` PICP, `279 -> 295 bp` MPIW)**.

## Repository Structure

| Path | Purpose |
|---|---|
| [manuscript/](manuscript/) | IEEE LaTeX source (`main.tex`) and paper figures (`rac_spt_pipeline.png`, `QRD_CQR.png`, `QRD_compare_study.png`) |
| [data/n2_dataset.csv](data/n2_dataset.csv) | Daily adjusted closes for 20 NSE equities and `^NSEI` (NIFTY 50) |
| [scripts/](scripts/) | Pipeline scripts: cache builder (`prepare.py`), backtest (`run.py`), verifier (`verify.py`), array exporter (`recover_v2_inputs.py`), and consistency checker (`check_v2_inputs.py`) |
| [results/](results/) | Daily returns (`daily.csv`), dated trades (`N2_trades_dated.csv`), logs (`run.log`, `verification.txt`), Step 1–9 tables/plots (`step_outputs/`), and model calibration/forecast records (`model_records/`) |
| [requirements.txt](requirements.txt) | Pinned Python 3.10 dependencies for reproducible execution |

## Run from Repository Root

Use Python 3.10 and install [requirements.txt](requirements.txt):

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

1. **Build local cache, run the RAC-SPT v2 backtest, and verify daily returns and trades:**

```bash
.venv/bin/python scripts/prepare.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/run.py > results/run.log
.venv/bin/python scripts/verify.py > results/verification.txt
```

2. **Export and verify internal calibration, forecast, width, and gate arrays:**

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/recover_v2_inputs.py > results/model_records/run.log
.venv/bin/python scripts/check_v2_inputs.py > results/model_records/checks.txt
```
