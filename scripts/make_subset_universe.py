#!/usr/bin/env python
"""Build a smaller-universe variant of a frozen market run (exploratory, not pre-registered).

    python scripts/make_subset_universe.py --market india --tag top20 --tickers HDFCBANK.NS ...

Reads the frozen hold-out config results/holdout/<market>/config_holdout.yaml and writes:
  data/raw/<market>_<tag>.csv      the cached price panel restricted to --tickers
  configs/<market>_<tag>.yaml      the frozen config with ONLY name, cache and tickers changed

load_market() reads every column of the cache, so a subset universe needs its own cache
file; the frozen cache, config and results are only read, never written.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--market", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tickers", nargs="+", required=True)
    a = ap.parse_args()

    src_cfg = Path(f"results/holdout/{a.market}/config_holdout.yaml").read_text(encoding="utf-8")
    cache = Path(f"data/raw/{a.market}.csv")
    panel = pd.read_csv(cache, index_col=0)
    missing = [t for t in a.tickers if t not in panel.columns]
    if missing:
        print(f"not in {cache}: {missing}")
        return 2
    if len(set(a.tickers)) != len(a.tickers):
        print("duplicate tickers")
        return 2

    out_cache = Path(f"data/raw/{a.market}_{a.tag}.csv")
    panel[a.tickers].to_csv(out_cache)
    # config derives index_cache as <cache stem>_index.csv: copy the frozen index bytes
    shutil.copyfile(cache.with_name(cache.stem + "_index.csv"),
                    out_cache.with_name(out_cache.stem + "_index.csv"))

    name = f"{a.market}_{a.tag}"
    text, n1 = re.subn(r"^name:\s*\S+\s*$", f"name: {name}", src_cfg, count=1, flags=re.M)
    text, n2 = re.subn(rf"^(\s*cache:\s*){re.escape(str(cache))}\s*$",
                       rf"\g<1>{out_cache}", text, count=1, flags=re.M)
    tick = ", ".join(f'"{t}"' for t in a.tickers)
    text, n3 = re.subn(r"^(\s*tickers:\s*)\[.*\]\s*$", rf"\g<1>[{tick}]", text, count=1,
                       flags=re.M)
    if (n1, n2, n3) != (1, 1, 1):
        print(f"config shape not understood: name={n1} cache={n2} tickers={n3}")
        return 2
    header = (f"# EXPLORATORY {a.tag} universe ({len(a.tickers)} stocks), derived from "
              f"results/holdout/{a.market}/config_holdout.yaml by scripts/make_subset_universe.py.\n"
              f"# Only name, data.cache and data.tickers differ from the frozen run.\n")
    out_cfg = Path(f"configs/{name}.yaml")
    out_cfg.write_text(header + text, encoding="utf-8")
    print(f"wrote {out_cache} ({panel[a.tickers].shape}) and {out_cfg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
