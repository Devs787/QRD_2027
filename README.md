# Regime-Aware Conformal Selective Pairs Trading (RAC-SPT)

[Manuscript LaTeX](manuscript/Updated_N2_IEEE/main.tex) · [Manuscript Figures](manuscript/Updated_N2_IEEE/) · [Results & Implementation](results/RAC-SPT/) · [Dataset](data/drive_n2/n2_dataset.csv)

**[`results/RAC-SPT/run.py`](results/RAC-SPT/run.py) is the canonical implementation for the manuscript (`manuscript/Updated_N2_IEEE/main.tex`).** All evaluations use the [20-stock NSE panel and NIFTY 50 benchmark](data/drive_n2/n2_dataset.csv) (`3,195` trading days, January 1, 2014 – December 15, 2026) across `22` walk-forward windows, producing **`0.059%` net return (`0.078` Sharpe, `0.119%` MaxDD, `75` candidate signals, `4` executed trades, `56.9% -> 59.0%` PICP, `279 -> 295 bp` MPIW)**.

## Repository Structure

| Path | Purpose |
|---|---|
| [manuscript/Updated_N2_IEEE/](manuscript/Updated_N2_IEEE/) | IEEE LaTeX source (`main.tex`) and the three paper figures (`rac_spt_pipeline.png`, `QRD_CQR.png`, `QRD_compare_study.png`) |
| [data/drive_n2/n2_dataset.csv](data/drive_n2/n2_dataset.csv) | Daily adjusted closes for 20 NSE stocks and `^NSEI` (NIFTY 50) |
| [results/RAC-SPT/](results/RAC-SPT/) | Canonical script (`run.py`), cache builder (`prepare.py`), verifier (`verify.py`), run logs, daily returns (`daily.csv`), dated trades (`N2_trades_dated.csv`), Step 1–9 outputs (`results_rac_spt_v2/`), and exported model arrays (`model_records/`) |
| [scripts/](scripts/) | Internal calibration/forecast exporter (`recover_v2_inputs.py`) and consistency checker (`check_v2_inputs.py`) |
| [requirements.txt](requirements.txt) | Pinned Python 3.10 dependencies for reproducible execution |

## Run the Scripts

Use Python 3.10 from the repository root and install [requirements.txt](requirements.txt):

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

1. **Run the full RAC-SPT v2 backtest and verify trades and daily returns:**

```bash
(cd results/RAC-SPT && ../../.venv/bin/python prepare.py && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv/bin/python run.py > run.log && ../../.venv/bin/python verify.py > verification.txt)
```

2. **Export and verify internal calibration, forecast, width, and gate arrays:**

```bash
.venv/bin/python scripts/recover_v2_inputs.py > results/RAC-SPT/model_records/run.log
.venv/bin/python scripts/check_v2_inputs.py > results/RAC-SPT/model_records/checks.txt
```
