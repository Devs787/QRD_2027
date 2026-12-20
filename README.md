# N2 · Regime-Aware Conformal Selective Pairs Trading

Open [the comparison dashboard](N2_workspace/index.html) or read the [sample audit](N2_workspace/README.md). The original paper and comparison PDF are in N2_workspace/reference/.

Run from this directory to refresh results/n2_paper using the local India top-20 data.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python scripts/run_n2_paper.py --config configs/n2_paper.yaml
```

The runner uses configs/india_top20.yaml for market data. The separate N2_workspace snapshot and dashboard have their own reproduction instructions.
