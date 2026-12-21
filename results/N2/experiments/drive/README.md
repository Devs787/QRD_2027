# N2 Drive backtest
Source https://drive.google.com/drive/folders/1igsj1V2iQ1AxJhtMtyoqnPha3_fsz6qk

The five supplied CSVs are in data/drive_n2. panel.csv and panel_index.csv are derived splits. The loader forward-fills 12 missing NIFTY observations. The folder supplies no model settings, filtered selection or daily portfolio ledger. Existing reconstruction assumptions are in configs/n2_drive.yaml. See log.txt for HMM convergence warnings. The comparison uses paper targets only after execution.

Run from the archive root in the project Python environment.

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_n2_paper.py --config configs/n2_drive.yaml
```
