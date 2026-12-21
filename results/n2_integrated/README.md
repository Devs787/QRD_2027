# Old runner with recovered v2 settings

Run at the extracted root in the project Python environment.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/run_n2_paper.py --config configs/n2_integrated.yaml
    python scripts/verify_n2_integrated.py

The integrated YAML enables a single v2 run with full intermediate exports. It uses the Drive prices, v2 normalized target and feature set, pooled training, one adaptive alpha per pair per window and the v2 cost and sizing rules. Other older modes remain available. The forecast export includes five final records without mature labels. The backtest does not load paper targets, inferred trades or recovered predictions.

The verification script compares exported arrays to v2 and then reads paper targets. The gate diagnostic assumes the inferred historical entry dates and sizes from Table VII. It fixes raw quantile predictions, the reference width, costs and risk multipliers. The entry edge falls as a symmetric conformal correction increases. At the largest compatible unsaturated size the interval is narrowest and the edge highest. For the September 2022 trade even this upper bound falls below cost. A blank indicates either a clipped size or no matching inferred trade. This is conditional evidence about v2, not a proof about other models or entry dates.
