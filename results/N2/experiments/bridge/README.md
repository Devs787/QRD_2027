# N2 reproduction using the original runner and supplied v2 components

From the archive root, use the project environment with Python 3.10 and the included dependency versions.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/run_n2_paper.py --config configs/n2_bridge.yaml
python scripts/compare_n2_bridge.py
```

The original runner still handles market loading and window construction. Only pooled_v2 routes through the new modules. The ordinary configuration keeps the previous implementation. The Drive panel and benchmark contain the same observations used for the earlier run. Missing benchmark sessions are forward-filled. The paper targets are used only by the second command.

## Reading the output

- comparison.csv contains the published metrics and four runs. trade_comparison.csv shows each ledger in time order. Dates and pairs are absent from the paper. Windows are numbered from zero in the code.
- Parameter transfer only is the earlier old-runner result, with HMM, per-pair models and different target and metric definitions. The new modes use v2 disjoint-pair selection, pooled models, normalized spreads, a 75% chronological split, a five-session embargo, NIFTY regime rules and v2 execution.
- Primary files in this directory use the old regime-specific alpha updates with the v2 rolling quantile and scoring pool. Recalibration occurs after five sessions. Forecast metrics are window averages on calibration data. Regime shares cover all 3,195 dates. Coverage includes the union of both pair lists, while trades use only the v2 selection.
- global/ reproduces the supplied v2 global updates. Its daily returns were compared to the previous standalone v2 execution. bear_ratio/ is an exploratory assumption applying the v1 Bear-to-base alpha ratio to v2, giving Bear alpha 0.20 and other regimes 0.40. The reported 60% is the nominal base target. The paper does not establish this variant.
- The 10 percentage point paper shortfall is a monitoring limit, not a measured maximum. The calculated shortfall column gives the measured maximum.
- Net bp includes position size. The three paper entries sum to 143.78 bp, or 0.14378% after ten-slot allocation before daily compounding. Applying the sizes again would double-count them.
- The first unresolved table is V. For further comparison obtain the original quantile model settings, calibration score histories, regime targets and dated bounds for TCS/HCLTECH on 17 June, 30 September and 13 October 2022. No signal was manually removed.
