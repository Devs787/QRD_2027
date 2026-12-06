"""Step 9: freeze paper-trading v1 (writes the manifest ONCE; refuses if it exists).

    python scripts/paper_freeze.py [--paper-config configs/paper/paper_v1.yaml]

Requires a clean git tree. Records: git commit, sha256 of the paper config, of the
strategy config and of every src/racspt module, the frozen ticker universe, and the
P(profit) model and regime-coverage prior fitted on history before start_date.
Starts nothing: daily runs are manual (scripts/paper_daily.py).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from racspt import paper as pp  # noqa: E402
from racspt.config import load_config  # noqa: E402
from racspt.data import load_market  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-config", default="configs/paper/paper_v1.yaml")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        print("refusing to freeze: commit your changes first\n" + dirty)
        return 1
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    pc = pp.load_paper_cfg(a.paper_config)
    root = Path(pc["ledger_dir"])
    if (root / "MANIFEST.json").exists():
        print(f"{root}/MANIFEST.json exists: {pc['version']} is already frozen")
        return 1
    cfg = load_config(pc["strategy_config"])
    hist_cfg = Path(pc["history_run"]) / "config.yaml"
    if pp.sha256_path(hist_cfg) != pp.sha256_path(Path(pc["strategy_config"])):
        print("strategy config differs from the config of the history run")
        return 1
    tickers = list(load_market(cfg).panel.columns)
    start = pd.Timestamp(pc["start_date"])
    art = pp.history_artifacts(pc, cfg, start)

    import joblib
    root.mkdir(parents=True, exist_ok=True)
    joblib.dump({k: art[k] for k in ("profit_model", "return_model", "base_rate")},
                root / "profit_models.joblib")
    art["regime_prior"].to_csv(root / "regime_prior.csv", index=False)
    manifest = {
        "version": pc["version"], "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit, "code_sha": pp.code_sha(ROOT / "src" / "racspt"),
        "paper_config": a.paper_config, "paper_config_sha": pp.sha256_path(Path(a.paper_config)),
        "strategy_config_sha": pp.sha256_path(Path(pc["strategy_config"])),
        "strategy": pc["strategy"], "mode": pc["mode"], "start_date": pc["start_date"],
        "universe": tickers, "index": cfg.data.index,
        "profit_models_sha": pp.sha256_path(root / "profit_models.joblib"),
        "regime_prior_sha": pp.sha256_path(root / "regime_prior.csv"),
        "profit_model_chosen": art["chosen_model"], "profit_n_train": art["n_train"],
        "profit_base_rate": art["base_rate"],
        "note": "P(profit) is informational only: not better than base rate (H3a/H4/B2).",
    }
    (root / "profit_models.joblib").chmod(0o444)
    (root / "regime_prior.csv").chmod(0o444)
    pp.write_manifest(root / "MANIFEST.json", manifest)
    print(f"frozen {pc['version']}: commit {commit[:10]}, {len(tickers)} tickers, "
          f"P(profit) model {art['chosen_model']} on {art['n_train']} signals "
          f"(base rate {art['base_rate']:.3f}); start {pc['start_date']}")
    print(art["regime_prior"].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
