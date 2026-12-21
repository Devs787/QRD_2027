# N2 | Updated research script and RAC-SPT v2

[Read the results report](N2_v2_full_results.pdf) or [inspect the performance table](results/racspt_v2/results_rac_spt_v2/step9_performance.csv).

The supplied script uses its default settings and the Drive price panel in data/drive_n2/n2_dataset.csv. N2_workspace/reference contains the paper and published targets for comparison only. The backtest produced four trades. The paper reports three.

## Reproduce RAC-SPT v2 with Python 3.10

Run from the repository root with the project environment activated. These commands replace generated outputs.

```bash
python -m pip install -r requirements.txt
(cd results/racspt_v2 && python prepare.py && python run.py > run.log)
(cd results/v2_repeat && python verify.py)
python scripts/recover_v2_inputs.py > results/v2_missing_inputs/run.log
python scripts/check_v2_inputs.py > results/v2_missing_inputs/checks.txt
```

The repeat folder keeps an independent CSV baseline for verification. Its verifier compares tables, derives dated trades and reconstructs daily portfolio returns. The recovery scripts export and check calibration scores, forecasts, adaptive alpha and signal decisions. The PDF summarizes the saved run and is a static report.

## Updated research script

Both implementations share the [Drive inputs](data/drive_n2). Their output folders are separate.

| Run | Script | Results | Trades | Net return |
|---|---|---|---:|---:|
| Updated research configuration | [Runner](scripts/run_n2_paper.py) | [Diagnostic run](results/n2_joint/diagnostic) | 3 | 0.140818% |
| RAC-SPT v2 defaults | [Supplied script](results/racspt_v2/run.py) | [Tables and figures](results/racspt_v2/results_rac_spt_v2) | 4 | 0.059295% |

The three-trade configuration was selected retrospectively using the paper comparison. An independent exact replication remains unconfirmed. See the [baseline](results/n2_recovered), [sensitivity runs](results/n2_sensitivity), [joint experiments](results/n2_joint) and [paper comparison](results/n2_joint/paper_comparison.csv).

Run from the project root after installing requirements. The first command regenerates the diagnostic outputs. The second verifies the stored results and updates comparison tables.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/run_n2_paper.py --config configs/n2_joint_diagnostic.yaml
PYTHONPATH=src python scripts/verify_n2_equations.py --config configs/n2_joint_diagnostic.yaml
```
