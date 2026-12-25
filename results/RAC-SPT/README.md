# RAC-SPT v2 — supplementary comparison

This run produced four trades. For the three trades in the [current manuscript](../../manuscript/QRD2027.pdf), use [Joint N2](../N2/).

[Report](report.pdf) · [Original script](main/run.py) · [Tables and figures](main/results_rac_spt_v2/) · [Dated trades](main/N2_trades_dated.csv)

The default run includes six strategies. The N2 row in the performance table denotes the dynamically sized strategy in this script. The separate [N2 research run](../N2/) uses a different calibration configuration.

[Model records](model_records/) include calibration scores, forecasts and signal decisions. [Verification](verification/) contains an independent repeat of the output tables and reconstructed daily returns.

## Run from the repository root

```bash
(cd results/RAC-SPT/main && python prepare.py && python run.py > run.log)
(cd results/RAC-SPT/verification && python verify.py)
python scripts/recover_v2_inputs.py > results/RAC-SPT/model_records/run.log
python scripts/check_v2_inputs.py > results/RAC-SPT/model_records/checks.txt
```

The first command builds a local price cache from the supplied CSV. The PDF is a static report of the saved run.
