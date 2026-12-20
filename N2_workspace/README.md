# N2 RAC-SPT replication

Open index.html locally. The comparison uses the values printed in N2_IEEE-6.pdf, with separate rows for the two Sharpe confidence limits. The executed trade count appears in both VI and VIII. The 7/43 tally counts rows, not independent tests. CSV files retain full run values. The saved directory preserves the original outputs. Rerun contains the new outputs.

## Table I and sample audit

| Setting | Paper | Local run |
|---|---|---|
| Equities | 20 | 20 |
| Aligned observations | 3195 | 3182 |
| Sample | 2014-01-01 to 2026-12-15 | 2014-01-02 to 2026-11-27 |
| Out of sample | 2016-01-21 to 2026-12-15 | 2016-01-22 to 2026-11-27 |
| Windows | 22 | 22 including partial tail |
| Formation / trading days | 504 / 126 | 504 / 126 |
| Cost per side | 10 bp | 10 bp plus 2 bp round-trip slippage |
| Fill delay | 0 days | 0 days |
| Slots | 10 | 10 |
| Coverage target | 60% | 60% |
| ACI delay | 5 days | 5 via forecast horizon |

The runner loads market data through configs/india_top20.yaml even though run.yaml specifies a December end date. The local equity cache ends in November. The first screening divergence is 117 versus 127 cointegration passes. The paper trades span windows 11–13. All local trades occur in window 11. Eight model convergence warnings appear in the rerun log. The available evidence does not isolate a single cause. Exact replication needs the paper's aligned input series and preprocessing details. No missing prices were invented to match the targets.

## Reproduce from N2_workspace

Use the existing project environment or install environment.txt in a fresh Python 3.10 environment. The following commands overwrite rerun outputs and rebuild the comparison. The original saved snapshot stays intact.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src ../.venv/bin/python scripts/run_n2_paper.py --config run.yaml > rerun/log.txt 2>&1
python3 report.py
```

For a standalone copy replace ../.venv/bin/python with your environment's Python. The original rerun used the parent project with the same inputs and a different output path. The included source and data are snapshots of that run.
