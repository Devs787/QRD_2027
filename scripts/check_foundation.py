#!/usr/bin/env python
"""One command that proves the foundation is sound before any milestone runs.

Everything here is a check that would catch a regression silently invalidating results:
configs parse, cached data matches its recorded SHA-256, the window grid is well formed,
every window has full history, no look-ahead, and two identical runs agree bit for bit.

Run it before and after any change to src/racspt/:

    python scripts/check_foundation.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.data import (  # noqa: E402
    clean_panel,
    load_market,
    load_panel,
    sha256_file,
)
from racspt.features import MAX_LOOKBACK  # noqa: E402
from racspt.pairs import hedge_ratio  # noqa: E402
from racspt.walkforward import (  # noqa: E402
    build_window_frame,
    make_windows,
    pair_window_positions,
    run_pair_conformal,
)

warnings.filterwarnings("ignore")

# SHA-256 of every cached input, as recorded in README.md. A mismatch means the data
# changed under us (Yahoo restates history), so no result is comparable to a past run.
EXPECTED_SHA = {
    "data/raw/india.csv": "d1a1ea9d41265bdcaeb449c00bc6cd0309658307e238c8fbbb77293711a23a19",
    "data/raw/india_index.csv": "7584f87dcb1b6b5b6e8e68c4fe58fde50febb607086058baf488b5ea2721204d",
    "data/raw/us.csv": "7d45d1bbf1ac1c4d5beb9fd6940e8dcb2317f92b129cb3e7222e532065f6f07c",
    "data/raw/us_index.csv": "dd45df4bd291b5910f1b0088b8d8a1566111e75e472dcb340d96d6ac293ab6ef",
    "data/raw/synthetic.csv": "e66665a3c9be59ca5156ba95cfc16967332c39de067bc125da01676c56785461",
    "data/raw/synthetic_index.csv": "785b9307ea692620d076816c8384e0b9541f16d3e805c2e5d03c1f1565076d80",
}

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
results: list[tuple[str, str, str]] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        results.append((PASS, name, detail or ""))
    except AssertionError as exc:
        results.append((FAIL, name, str(exc)))
    except FileNotFoundError as exc:
        results.append((SKIP, name, f"missing input: {exc}"))
    except Exception as exc:  # noqa: BLE001
        results.append((FAIL, name, f"{type(exc).__name__}: {exc}"))


# --------------------------------------------------------------------------- checks


def c_configs() -> str:
    names = []
    for n in ("india", "us", "synthetic"):
        cfg = load_config(f"configs/{n}.yaml")
        assert cfg.seed == 42, f"{n}: seed is {cfg.seed}, expected 42 from the config"
        names.append(f"{n}({len(cfg.data.tickers)} tickers)")
    return ", ".join(names)


def c_checksums() -> str:
    changed = []
    for path, want in EXPECTED_SHA.items():
        if not Path(path).exists():
            raise FileNotFoundError(path)
        got = sha256_file(path)
        if got != want:
            changed.append(f"{path}: {got[:12]} != {want[:12]}")
    assert not changed, "cached data changed: " + "; ".join(changed)
    return f"{len(EXPECTED_SHA)} files match README.md"


def c_cleaning() -> str:
    out = []
    for n in ("india", "us"):
        cfg = load_config(f"configs/{n}.yaml")
        panel = load_panel(cfg.data.cache)
        clean, rep = clean_panel(panel, cfg.data.max_missing_frac, cfg.data.ffill_limit)
        assert clean.isna().sum().sum() == 0, f"{n}: NaNs survived cleaning"
        out.append(f"{n} {clean.shape}")
    return ", ".join(out)


def c_index_alignment() -> str:
    out = []
    for n in ("india", "us"):
        cfg = load_config(f"configs/{n}.yaml")
        mkt = load_market(cfg)
        assert mkt.index.index.equals(mkt.panel.index), f"{n}: index not on the panel calendar"
        assert mkt.index.isna().sum() == 0, f"{n}: NaNs in the aligned index"
        assert mkt.panel.isna().sum().sum() == 0, f"{n}: NaNs in the panel"
        out.append(f"{n} {len(mkt.panel)} rows (trimmed {mkt.n_trimmed})")
    return ", ".join(out)


def c_window_grid() -> str:
    out = []
    for n in ("india", "us", "synthetic"):
        cfg = load_config(f"configs/{n}.yaml")
        panel = load_market(cfg).panel
        allw = make_windows(panel.index, cfg, apply_holdout=False)
        vis = make_windows(panel.index, cfg)
        for w in allw:
            assert w.form_start >= MAX_LOOKBACK, f"{n} {w.label()}: inside warm-up"
            assert w.n_formation == cfg.windows.formation_days
            assert w.n_trading == cfg.windows.trading_days
        for a, b in zip(allw[:-1], allw[1:]):
            assert a.trade_end == b.trade_start, f"{n}: trading blocks do not tile"
        hid = len(allw) - len(vis)
        assert hid == (cfg.windows.holdout_windows if cfg.holdout else 0), \
            f"{n}: {hid} windows hidden"
        out.append(f"{n} {len(allw)}w/{len(vis)}vis")
    return ", ".join(out)


def _one_pair(market: str = "synthetic", wi: int = 2):
    cfg = load_config(f"configs/{market}.yaml")
    mkt = load_market(cfg)
    panel, idx = mkt.panel, mkt.index
    w = make_windows(panel.index, cfg)[wi]
    a, b = "P1A", "P1B"
    la = np.log(panel[a].to_numpy()[w.form_start : w.form_end])
    lb = np.log(panel[b].to_numpy()[w.form_start : w.form_end])
    alpha, beta = hedge_ratio(la, lb)
    return cfg, panel, idx, w, a, b, alpha, beta


def c_boundary() -> str:
    cfg, panel, idx, w, a, b, alpha, beta = _one_pair()
    frame = build_window_frame(panel, idx, w, a, b, alpha, beta, cfg)
    f_lo, f_hi, t_lo, t_hi = pair_window_positions(frame, w)
    assert frame.index[f_lo] == w.form_start_date
    assert frame.index[t_lo] == w.trade_start_date
    assert f_hi == t_lo
    assert f_hi - f_lo == cfg.windows.formation_days
    assert t_hi - t_lo == cfg.windows.trading_days
    # f_lo is small by design: the warm-up rows are CONSUMED by the rolling windows and
    # then dropped, so few survive in the frame. The invariant that matters is that the
    # formation block kept its full length, which is asserted above.
    return f"frame={len(frame)} warmup_kept={f_lo} form={f_hi - f_lo} trade={t_hi - t_lo}"


def c_calibration_matures_inside_formation() -> str:
    from racspt.forecast import make_train_split

    cfg = load_config("configs/india.yaml")
    h = cfg.features.horizon
    s = make_train_split(cfg.windows.formation_days, cfg)
    assert s.cal_hi - 1 + h < cfg.windows.formation_days, \
        "the last calibration target matures outside the formation window"
    assert s.train_hi - 1 + h < s.cal_lo, "the gap does not separate train from calibrate"
    assert s.n_cal == cfg.conformal.cal_window
    return f"train={s.n_train} gap={h} cal={s.n_cal} drop={cfg.windows.formation_days - s.cal_hi}"


def c_no_lookahead() -> str:
    cfg, panel, idx, w, a, b, alpha, beta = _one_pair()
    clean = run_pair_conformal(build_window_frame(panel, idx, w, a, b, alpha, beta, cfg),
                               cfg, w, mode="aci")
    cut_off = 10
    cut = w.trade_start + cut_off
    pt = panel.copy()
    pt.iloc[cut + 1 :, pt.columns.get_loc(a)] *= 1.5
    pt.iloc[cut + 1 :, pt.columns.get_loc(b)] *= 0.7
    it = idx.copy()
    it.iloc[cut + 1 :] *= 0.4
    tampered = run_pair_conformal(build_window_frame(pt, it, w, a, b, alpha, beta, cfg),
                                  cfg, w, mode="aci")
    n = cut_off + 1
    assert not np.allclose(clean["y_hat"].to_numpy()[n:], tampered["y_hat"].to_numpy()[n:]), \
        "the perturbation did nothing: this check would pass vacuously"
    for col in ("y_hat", "q", "lower", "upper", "alpha_t"):
        np.testing.assert_allclose(
            clean[col].to_numpy()[:n], tampered[col].to_numpy()[:n], rtol=1e-12,
            err_msg=f"{col} at days <= t moved when FUTURE prices changed",
        )
    return f"{n} days immune to a future perturbation"


def c_determinism() -> str:
    cfg, panel, idx, w, a, b, alpha, beta = _one_pair()
    frame = build_window_frame(panel, idx, w, a, b, alpha, beta, cfg)
    r1 = run_pair_conformal(frame, cfg, w, mode="aci")
    r2 = run_pair_conformal(frame, cfg, w, mode="aci")
    pd.testing.assert_frame_equal(r1, r2)
    return "two runs bit-identical"


def c_aci_actually_adapts() -> str:
    """Spec red flag: identical C1 and C2 output means ACI is not updating."""
    cfg, panel, idx, w, a, b, alpha, beta = _one_pair()
    frame = build_window_frame(panel, idx, w, a, b, alpha, beta, cfg)
    split = run_pair_conformal(frame, cfg, w, mode="split")
    aci = run_pair_conformal(frame, cfg, w, mode="aci")
    assert split["alpha_t"].nunique() == 1, "C1 adapted alpha; it must not"
    assert aci["alpha_t"].nunique() > 1, "C2 never moved alpha: ACI is not updating"
    assert not np.allclose(split["q"], aci["q"]), "C1 and C2 gave identical quantiles"
    return (f"split alpha fixed at {split['alpha_t'].iloc[0]:.3f}; "
            f"aci alpha {aci['alpha_t'].min():.3f}..{aci['alpha_t'].max():.3f}")


def c_prototype_not_imported() -> str:
    import subprocess

    out = subprocess.run(
        ["grep", "-rn", "--exclude=check_foundation.py",
         "^ *\\(import\\|from\\) .*rac_spt_prototype", "src/", "scripts/", "tests/"],
        capture_output=True, text=True,
    )
    assert not out.stdout.strip(), f"the prototype is imported:\n{out.stdout}"
    return "prototype is reference-only"


def main() -> int:
    check("configs load, seed from config", c_configs)
    check("cached data matches README checksums", c_checksums)
    check("cleaning leaves no NaNs", c_cleaning)
    check("index aligned to panel calendar", c_index_alignment)
    check("window grid: warm-up, sizes, tiling, holdout", c_window_grid)
    check("formation/trading boundary resolved by date", c_boundary)
    check("calibration targets mature inside formation", c_calibration_matures_inside_formation)
    check("NO LOOK-AHEAD under future perturbation", c_no_lookahead)
    check("determinism: identical reruns", c_determinism)
    check("ACI adapts, split does not", c_aci_actually_adapts)
    check("prototype never imported", c_prototype_not_imported)

    width = max(len(n) for _, n, _ in results)
    print("=" * (width + 30))
    print("RAC-SPT foundation check")
    print("=" * (width + 30))
    for status, name, detail in results:
        mark = {PASS: "  ok  ", FAIL: " FAIL ", SKIP: " skip "}[status]
        print(f"[{mark}] {name:<{width}}  {detail}")
    n_fail = sum(1 for s, _, _ in results if s == FAIL)
    n_skip = sum(1 for s, _, _ in results if s == SKIP)
    print("=" * (width + 30))
    print(f"{len(results) - n_fail - n_skip} passed, {n_fail} failed, {n_skip} skipped")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
