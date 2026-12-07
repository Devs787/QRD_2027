"""Read-only summary of the forward paper-trading ledger (v1, US, A5 + Regime-ACI).

    python scripts/paper_summary.py                 # print, and save a dated copy
    python scripts/paper_summary.py --no-save

Never writes to the ledger. Output copy: results/paper_forward/summary_<last day>.md.
The portfolio figure is the sum of closed-trade net returns / K (equal-budget slots),
the same convention as the backtest; open positions are NOT marked to market.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

PAPER = Path.home() / "QRD_paper"
CONFIG = "configs/paper/paper_v1.yaml"
OUT = Path(__file__).resolve().parents[1] / "results" / "paper_forward"


def tbl(df: pd.DataFrame, index: bool = True) -> str:
    """Plain fixed-width table in a code fence (no extra dependency)."""
    return "```\n" + df.to_string(index=index, float_format=lambda v: f"{v:.4f}") + "\n```"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--ledger", help="ledger directory (default: from the paper config)")
    a = ap.parse_args()

    sys.path.insert(0, str(PAPER / "src"))
    from racspt import paper as pp
    pc = pp.load_paper_cfg(str(PAPER / CONFIG))
    k = yaml.safe_load((PAPER / pc["strategy_config"]).read_text())["pairs"]["K"]
    led = pp.Ledger(Path(a.ledger) if a.ledger else PAPER / pc["ledger_dir"])
    problems = led.verify()

    pred = led.read_all("predictions")
    fills = led.read_all("fills")
    outs = led.read_all("trade_outcomes")
    ivs = led.read_all("interval_outcomes")

    L = [f"# Paper trading v1: forward evidence summary", "",
         f"- strategy: {pc['strategy']} ({pc['mode']}), start {pc['start_date']}, K = {k}",
         f"- ledger integrity: {'ok' if not problems else problems}"]
    if pred.empty:
        L += ["- sessions recorded: **0** (no forward evidence yet)"]
        last = "none"
    else:
        days = sorted(pred["date"].unique())
        last = str(days[-1])[:10]
        L += [f"- sessions recorded: **{len(days)}** ({str(days[0])[:10]} .. {last}), "
              f"windows {sorted(pred['window'].unique().tolist())}",
              "", "## Daily decisions (pair-days)", "",
              tbl(pred["decision"].value_counts().rename_axis("decision").to_frame("n"))]
        open_ = pred[(pred["date"] == days[-1]) & (pred["position_after_close"] != 0)]
        L += ["", f"## Open positions after {last}: {len(open_)}"]
        if len(open_):
            L += ["", tbl(open_[["pair", "position_after_close", "weight", "zscore", "regime"]],
                          index=False)]

    L += ["", "## Trades", "", f"- fills (entries): {len(fills)}",
          f"- closed trades: {len(outs)}"]
    if len(outs):
        net = outs["net_return"]
        L += [f"- win rate: {(net > 0).mean():.1%}",
              f"- mean net return per trade (gross weight units): {net.mean():.4%}",
              f"- total costs (trading + borrow): "
              f"{(outs['cost_trading'] + outs['cost_borrow']).sum():.4%}",
              f"- portfolio net return, closed trades / K: {net.sum() / k:.4%}",
              "", tbl(outs[["trade_id", "side", "weight", "holding_days", "gross_return",
                             "net_return", "exit_reason"]], index=False)]

    L += ["", "## 90% interval coverage (matured forecasts)", ""]
    ivs = ivs.dropna(subset=["covered"]) if len(ivs) else ivs
    if len(ivs):
        ivs["covered"] = ivs["covered"].astype(str).str.lower().eq("true")
        by = ivs.groupby("regime")["covered"].agg(["mean", "size"]).rename(
            columns={"mean": "coverage", "size": "n"})
        L += [f"- overall: {ivs['covered'].mean():.3f} (n = {len(ivs)}; target 0.90)", "",
              tbl(by)]
    else:
        L += ["- none matured yet (a forecast matures h sessions after it is issued)"]

    L += ["", "_Too few sessions for any inference: several months are needed before "
              "forward results can be compared with the backtest. Verdict stays NO_TRADE._"]
    text = "\n".join(L)
    print(text)
    if not a.no_save:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"summary_{last}.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
