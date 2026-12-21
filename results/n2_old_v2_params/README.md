Run from the extracted project root with dependencies installed.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/run_n2_paper.py --config configs/n2_old_v2_params.yaml

The original N2 runner uses compatible numerical settings from RAC-SPT v2. Blank original settings in settings.csv indicate previously implicit defaults. The original algorithms remain in place, including HMM regime classification, beta stability, net shadow-profit screening, per-pair training, raw spread forecast targets and regime-specific alpha updates. The v2 model pools data and uses different features and scaling. Five HMM convergence warnings appear in run.log. Original and updated inputs have matching hashes. Daily returns reconcile with the trade ledger. Comparison figures are from the previous Drive and v2 runs and the paper, and are not read by the backtest.
