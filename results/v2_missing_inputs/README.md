# Recomputed intermediates from the supplied v2 script

These files reproduce the local v2 execution. They are not the original paper ledger. The shared script was instrumented in memory to save model arrays. The source on disk was unchanged. The market input is the supplied Drive CSV. No published trade values were used.

- calibration.csv contains the 20th and 80th percentile predictions, observed targets and CQR scores for each calibration example.
- forecast_history.csv records a forecast at each pair-date. Five final outcomes are unavailable because of the five-session horizon. Alpha is updated on maturity with gamma 0.01, clipped to [0.02, 0.90] for the quantile. The maximum pool size is 1500. Alpha is specific to a pair and window, shared across regimes. The alpha and alpha_bear arguments in settings.json refer to v1. N2 uses alpha_v2.
- reference_widths.csv records the median corrected calibration width per fitted window. Four of 22 windows had no valid pair. CQR_width_bp is in basis points. Other width and score fields use decimal returns normalized by 1 + beta.
- decision_trace.csv shows all N2 decisions. raw_size is before the Bear multiplier, n2_size is after the multiplier and gate. The original step6 file contains N1 sizes.
- settings.json records this runtime. The historical environment used to produce the paper is unknown.

From the extracted project root, use the project Python environment and run python scripts/recover_v2_inputs.py then python scripts/check_v2_inputs.py. The latter compares the exports to the previous v2 CSVs.
