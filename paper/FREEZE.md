# Pre-hold-out code freeze (`v1.0-frozen`, 2026-12-05)

This file records the exact state that the M8 hold-out is run from (spec Section 6, M8).
After the tag, no code, config or parameter changes are made in response to hold-out
results.

## What is frozen

| Item | Value |
|---|---|
| Git tag | `v1.0-frozen` (annotated: "RAC-SPT pre-holdout code freeze"), on the commit that adds this file |
| `configs/india.yaml` sha256 | `80c8c454b366938a2f3a600b34f030b40cc2aa6372fb274ee0063f6ff19b0cba` (last changed 2026-12-02, before any results) |
| `configs/us.yaml` sha256 | `d6f1ed70af184c4ea0c05ee794d0b16c698ff7c280a54f5c8599241b9397ebae` (last changed 2026-12-02) |
| `data/raw/india.csv` | `d1a1ea9d41265bdcaeb449c00bc6cd0309658307e238c8fbbb77293711a23a19` |
| `data/raw/india_index.csv` | `7584f87dcb1b6b5b6e8e68c4fe58fde50febb607086058baf488b5ea2721204d` |
| `data/raw/us.csv` | `7d45d1bbf1ac1c4d5beb9fd6940e8dcb2317f92b129cb3e7222e532065f6f07c` |
| `data/raw/us_index.csv` | `dd45df4bd291b5910f1b0088b8d8a1566111e75e472dcb340d96d6ac293ab6ef` |
| Headline settings | ols_z + shrink, h = 5, z_entry = 2.0, α = 0.10, alpha_gate = 0.50, γ = 0.01, cal_window = 126, sticky_prior = 100, seed = 42, 200 placebo seeds |

## Checks run immediately before tagging

| Check | Result |
|---|---|
| `pytest` | 159 passed, 0 failed |
| `python scripts/check_foundation.py` | 11 passed, 0 failed (includes the no-look-ahead, determinism and README-checksum checks) |
| Development results reproduce | Re-running `run_walkforward.py` for India and the US from the freeze candidate gives byte-identical `returns`, `events`, `trades`, `forecasts`, `windows`, `placebo`, `summary`, `coverage` and `regime_states` CSVs vs `results/<market>/` (produced at b0aa6cf) |
| New `placebo_returns.csv` | Per-seed Sharpes reproduce `placebo.csv` to 4e-14 (CSV rounding); seed 0 equals the `P_random` column |
| Hold-out untouched | `results/holdout/` does not exist; every development run used `holdout: true` (the hold-out windows are removed from the window list, spec 5.1) |
| RQ4 | All dimensions run; 22 predictions scored, 16 supported / 6 falsified (`paper/c2_coverage_investigation.md` Section 13) |

The only code changes since the development results are additive:
- `placebo_returns.csv`, needed for a placebo comparison over the hold-out dates only;
- the hold-out tooling.

## Hold-out procedure (run once)

```bash
python scripts/run_holdout.py --markets india us     # refuses unless HEAD is v1.0-frozen,
                                                     # the tree is clean, and it has not run
python scripts/evaluate_holdout.py --markets india us   # read-only, may be re-run
```

`run_holdout.py` derives each hold-out config from the frozen `configs/<m>.yaml`. It
changes exactly two lines, `holdout: false` and `name: <m>_holdout`, and a test checks
that every other setting is identical. It then runs the full walk-forward.

`evaluate_holdout.py` first does two checks:
- the development windows of that run must reproduce `results/<m>/`;
- the hold-out window ids must be exactly the windows absent from development.

It then scores only the last 2 windows:
- C1/C2/C3 coverage with a pair-window CI, MPIW and interval score;
- OOS R² and sign accuracy;
- Sharpe and max drawdown;
- accepted vs rejected returns, with trade-level and window-cluster CIs;
- drop top 3/5;
- a placebo over the hold-out dates;
- performance by filtered regime;
- the M5 rule, pooled.

**Known limitation, stated before the run.** In the development data A3 accepts only 2–3%
of z-signals, about 0–3 trades per two windows. On a 2-window hold-out the
accepted-vs-rejected comparison, its CIs and drop-top-3/5 may therefore be undefined (NaN)
or rest on a handful of trades. The window-cluster CI has at most 2 clusters per market.
If so, it is reported as such, not worked around.
