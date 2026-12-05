# CLAUDE.md — working rules for this repo

Read `RAC-IMPLEMENTATION.MD` first. It is the pre-registered spec and it wins every
disagreement with this file.

## Hard rules
1. **Explain from fundamentals.** For every file, explain what each function/class does
   and *why* each data structure was chosen (list vs tuple vs dict vs set vs ndarray vs
   DataFrame). The developer rewrites each module himself.
2. **One milestone per session** (spec Section 10). Do not start the next milestone until
   the current one's acceptance checks pass, with real printed output.
3. **No look-ahead, ever.** Pair selection, model training, HMM fitting and any
   normalisation use formation-window data only. A conformal residual becomes usable only
   after its target matures (h days after the forecast). Regime labels are *filtered*
   (data up to t) — never Viterbi (`model.predict()`), never smoothed.
4. **No hidden magic numbers.** Every setting comes from `configs/*.yaml`, including `seed`.
5. **Do not invent results.** If a run fails, or looks too good (OOS Sharpe > 3, coverage
   exactly 0.900 everywhere, identical returns across strategies), say so and investigate.
6. **Ask before** adding a dependency outside spec Section 3, or changing any formula in
   Section 5 or the protocol in Section 6.
7. The spec is **pre-registered**: do not edit Sections 5–9 once results exist.

## Layout
- `src/racspt/` — library code (import as `racspt.<module>`; `pytest.ini` sets `pythonpath = src`).
- `scripts/` — thin CLI entry points, no business logic.
- `tests/` — `pytest` must pass before every commit to `main`.
- `prototype/rac_spt_prototype.py` — the original working script. **Reference only; never imported.**
- `data/`, `results/`, `practice/` — git-ignored, regenerable.

## Commands
```bash
source .venv/bin/activate
pytest                              # unit + acceptance tests
python scripts/check_foundation.py  # end-to-end invariants; run before AND after edits
```

`check_foundation.py` must stay green. It is the no-look-ahead, determinism and
calendar-consistency gate; if a change makes it fail, the change is wrong until proven
otherwise.

## Load data through one door
Never call `load_panel` / `clean_panel` / `align_index_to_panel` directly in a script.
Use `racspt.data.load_market(cfg)`. It reads the cache, cleans, and trims the panel and
index to a shared calendar. Two scripts loading data differently already caused one bug
where the window grids disagreed by a day.
