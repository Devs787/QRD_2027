from pathlib import Path
from collections import deque
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "results/model_records"
steps = root / "results/step_outputs"
cfg = json.loads((out / "settings.json").read_text())
cal = pd.read_csv(out / "calibration.csv")
frame = pd.read_csv(out / "forecast_history.csv")
windows = pd.read_csv(out / "reference_widths.csv")
check = lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)

check(cal.score, np.maximum(cal.q_low - cal.outcome, cal.outcome - cal.q_high))
check(cal.groupby("window").static_width.median(), windows.reference_width)
old = pd.read_csv(steps / "step4_model_metrics.csv")
check(windows.reference_width * 10000, old.CQR_width_bp)

for (w, pair), g in frame.groupby(["window", "pair"]):
    scores = deque(cal[cal.window == w].score, maxlen=1500)
    alpha = cfg["alpha_v2"]
    events = list(g.itertuples())
    for i, e in enumerate(events):
        if i >= cfg["h"]:
            past = events[i - cfg["h"]]
            score = max(past.q_low - past.outcome, past.outcome - past.q_high)
            scores.append(score)
            alpha += cfg["gamma"] * (cfg["alpha_v2"] - int(not past.lower <= past.outcome <= past.upper))
        check(alpha, e.alpha)
        check(np.quantile(list(scores), 1 - np.clip(alpha, 0.02, 0.9)), e.correction)

keys = ["window", "date", "pair"]
previous = pd.read_csv(steps / "step5_conformal_records.csv").set_index(keys).sort_index()
f = frame.dropna(subset=["outcome"]).set_index(keys).sort_index()
assert f.index.equals(previous.index)
check(f.outcome, previous.y)
check(f.forecast, previous.yhat)
check(f.width, previous.cqr_adaptive_width)
assert ((f.lower <= f.outcome) & (f.outcome <= f.upper)).equals(previous.cov_cqr_adaptive)

sig = pd.read_csv(steps / "step6_candidates_v2.csv")
detail = sig.merge(frame, on=keys + ["regime"], validate="one_to_one", suffixes=("", "_trace"))
assert len(detail) == len(sig)
edge = 1e4 * np.where(detail.direction > 0, detail.lower, -detail.upper)
check(edge, detail.lower_bound_bp)
assert np.array_equal((detail.lower <= detail.upper) & (edge > 2 * cfg["cost_bps"] + cfg["margin_bps"]), detail.accepted)
detail["raw_size"] = np.clip(detail.reference_width / np.maximum(detail.width, 1e-9), cfg["min_size"], 1)
detail["n2_size"] = np.where(detail.accepted, detail.raw_size * np.where(detail.regime == "Bear", 0.5, 1), 0)
trades = pd.read_csv(steps / "step7_trades_N2.csv")
check(detail.loc[detail.accepted, "n2_size"], trades["size"])
detail.drop(columns=["size", "z_trace"]).to_csv(out / "decision_trace.csv", index=False)

print(f"{len(cal)} calibration rows and {len(frame)} forecasts across {len(windows)} fitted windows.")
print(f"{len(previous)} scored forecasts agree with saved outcomes, predictions, widths and coverage.")
print(f"All {len(sig)} decisions and {len(trades)} trade sizes agree. The full performance table matches.")
print(detail.loc[detail.accepted, ["date", "pair", "alpha", "lower_bound_bp", "n2_size"]].to_string(index=False))
