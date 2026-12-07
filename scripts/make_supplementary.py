"""Build the supplementary-material zip for the India vs US paper (read-only on results).

    python scripts/make_supplementary.py            # -> ~/Downloads/RAC_SPT_supplementary.zip

Contents: configs, reproduction docs, comparison and audit tables, the frozen runs' daily
returns / trades / windows / summaries (large per-day forecast and event files are left
out: REPRODUCE.md regenerates them), the shareable report PDF and the reference check.
A MANIFEST.csv inside lists every file with its SHA-256.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_FILES = ("returns.csv", "trades.csv", "windows.csv", "summary.csv", "coverage.csv",
                 "placebo.csv", "regime_states.csv", "config_holdout.yaml", "commit.txt",
                 "data_sha.txt")
GLOBS = ["configs/*.yaml", "configs/audit/*.yaml", "docs/REPRODUCE.md",
         "docs/PAPER_SCHEDULE.md", "RAC-IMPLEMENTATION.MD", "requirements.txt",
         "results/report/india_vs_us_v2/*", "results/report/india_vs_us_top20/*",
         "results/audit_india_us/analysis_v2/*", "results/research_30y/step5_costs_v2/report.txt",
         "paper/RAC_SPT_India_vs_US_comparison.pdf", "paper/ieee/reference_check.csv",
         "paper/figures/compare/*.png", "paper/figures/compare_top20/*.png"]

README = """# RAC-SPT India vs US: supplementary material

Code commit: {commit} (repository QRD_2027); frozen method: tag v1.0-frozen, commit
cfbc1dea96f806bba3c4c1d07ed773d5046392ef. See docs/REPRODUCE.md for the exact commands,
environment and data hashes; MANIFEST.csv lists every file in this archive with SHA-256.

- results/holdout/<market>/      frozen walk-forward + hold-out (ORIGINAL costs:
                                 India 10 bp, US 5 bp per side, same-close fill)
- results/report/                India vs US comparison tables (original costs)
- results/audit_india_us/analysis_v2/  REALISTIC-cost / delay audit, statistics (block
                                 bootstrap, Newey-West, Holm), benchmarks, regimes, pairs,
                                 ACI, sizing/risk, survivorship (US 2014 members)
- results/research_30y/step5_costs_v2/report.txt  30-year US cost study
- configs/                       every setting used, including seed 42

Final verdict: NO_TRADE. No result here is statistically significant evidence of a
profitable strategy.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "Downloads" / "RAC_SPT_supplementary.zip"))
    a = ap.parse_args()
    files = sorted({p for g in GLOBS for p in ROOT.glob(g) if p.is_file()})
    for m in ("india", "us"):
        files += [ROOT / "results/holdout" / m / f for f in HOLDOUT_FILES
                  if (ROOT / "results/holdout" / m / f).exists()]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    man = io.StringIO()
    w = csv.writer(man)
    w.writerow(["path", "bytes", "sha256"])
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            rel = f.relative_to(ROOT).as_posix()
            z.write(f, rel)
            w.writerow([rel, f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()])
        z.writestr("README.md", README.format(commit=commit))
        z.writestr("MANIFEST.csv", man.getvalue())
    print(f"{len(files)} files -> {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
