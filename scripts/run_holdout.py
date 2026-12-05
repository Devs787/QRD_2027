#!/usr/bin/env python
"""M8: run the hold-out ONCE, from the frozen code (spec Section 6 and M8).

The hold-out config is *derived* from the frozen ``configs/<market>.yaml``: exactly two
lines change, ``holdout: true -> false`` and ``name: <m> -> <m>_holdout``. Nothing else
can differ, because nothing else is written. A separate name keeps the run's pair cache
in ``results/pairs/<m>_holdout`` so the development cache is never touched. That cache is
seeded with the development tables; their keys are re-validated, so only the two
hold-out windows are actually computed.

Guards, each of which refuses to run:
* HEAD must carry the ``v1.0-frozen`` tag and no tracked file may be modified, so the
  results are produced by exactly the frozen code;
* ``results/holdout/<m>/`` must not exist, so the hold-out is run once, not re-run
  until it looks better.

Then run ``scripts/evaluate_holdout.py`` (read-only; may be re-run freely).

Usage:
    python scripts/run_holdout.py --markets india us
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

FREEZE_TAG = "v1.0-frozen"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          check=False).stdout.strip()


def derive_config(text: str, market: str) -> str:
    """The frozen config with only ``holdout`` and ``name`` changed.

    ``re.subn`` counts the substitutions: each line must be found exactly once, or the
    config has a shape this script does not understand and it stops.
    """
    text, n1 = re.subn(r"^holdout:\s*true\b", "holdout: false", text, flags=re.M)
    text, n2 = re.subn(rf"^name:\s*{re.escape(market)}\s*$", f"name: {market}_holdout",
                       text, flags=re.M)
    if (n1, n2) != (1, 1):
        raise ValueError(f"{market}: expected one 'holdout: true' and one 'name: {market}' "
                         f"line, found {n1} and {n2}")
    return text


def preflight(markets, tags_at_head, tree_dirty: bool, holdout_root: Path) -> str | None:
    """Why the hold-out must not run now, or ``None`` if it may.

    Pure function of its inputs (no git calls inside) so each refusal can be unit-tested.
    """
    if FREEZE_TAG not in tags_at_head:
        return f"HEAD is not tagged {FREEZE_TAG} (tags at HEAD: {list(tags_at_head) or 'none'})"
    if tree_dirty:
        return "tracked files are modified; the run would not be the frozen code"
    for mk in markets:
        if (holdout_root / mk).exists():
            return f"{holdout_root / mk} exists -- the hold-out for {mk} has already been run"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--markets", nargs="+", default=["india", "us"])
    args = ap.parse_args()

    problem = preflight(args.markets, git("tag", "--points-at", "HEAD").split(),
                        bool(git("status", "--porcelain", "--untracked-files=no")),
                        Path("results/holdout"))
    if problem:
        print(f"refused: {problem}")
        return 2

    for mk in args.markets:
        out = Path("results/holdout") / mk
        out.mkdir(parents=True)
        (out / "RUN_STARTED").write_text(
            f"{datetime.now().isoformat(timespec='seconds')} {git('rev-parse', 'HEAD')} "
            f"{FREEZE_TAG}\n", encoding="utf-8")
        cfg_path = out / "config_holdout.yaml"
        cfg_path.write_text(derive_config(
            Path(f"configs/{mk}.yaml").read_text(encoding="utf-8"), mk), encoding="utf-8")

        dev_pairs, ho_pairs = Path("results/pairs") / mk, Path("results/pairs") / f"{mk}_holdout"
        ho_pairs.mkdir(parents=True, exist_ok=True)
        for f in sorted(dev_pairs.glob("W*.*")):          # W00.csv, W00.key, ...
            shutil.copy2(f, ho_pairs / f.name)

        for cmd in (["scripts/pairs_report.py", "--config", str(cfg_path)],
                    ["scripts/run_walkforward.py", "--config", str(cfg_path),
                     "--out", str(out)]):
            print(f"\n$ python {' '.join(cmd)}", flush=True)
            rc = subprocess.run([sys.executable, *cmd], check=False).returncode
            if rc != 0:
                print(f"{mk}: {cmd[0]} failed with exit code {rc}")
                return rc
    print("\nhold-out run complete. Next: python scripts/evaluate_holdout.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
