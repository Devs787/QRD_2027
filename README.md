# N2 full-period reconstruction

[Comparison dashboard](N2_workspace/index.html) · [Assumptions and input sources](N2_workspace/README.md)

Run from the project root with the existing Python environment.

```bash
.venv/bin/python scripts/prepare_n2.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python scripts/run_n2_paper.py --config configs/n2_paper.yaml
```

Outputs go to results/n2_reproduction. The separate N2_workspace package contains a snapshot of this run and its own report command. The older results/n2_paper directory covers the shorter sample.
