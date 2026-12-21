# N2 | RAC-SPT v2

[Read the results report](N2_v2_full_results.pdf) or [inspect the performance table](results/racspt_v2/results_rac_spt_v2/step9_performance.csv).

The supplied script uses its default settings and the Drive price panel in data/drive_n2/n2_dataset.csv. N2_workspace/reference contains the paper and published targets for comparison only. The backtest produced four trades. The paper reports three.

## Reproduce with Python 3.10

Run from the repository root with the project environment activated. These commands replace generated outputs.

```bash
python -m pip install -r requirements.txt
(cd results/racspt_v2 && python prepare.py && python run.py > run.log)
(cd results/v2_repeat && python verify.py)
python scripts/recover_v2_inputs.py > results/v2_missing_inputs/run.log
python scripts/check_v2_inputs.py > results/v2_missing_inputs/checks.txt
```

The repeat folder keeps an independent CSV baseline for verification. Its verifier compares tables, derives dated trades and reconstructs daily portfolio returns. The recovery scripts export and check calibration scores, forecasts, adaptive alpha and signal decisions. The PDF summarizes the saved run and is a static report.
