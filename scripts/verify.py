from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / "results/step_outputs"
cache_files = list((ROOT / "data/cache").glob("*.pkl"))
if cache_files:
    px, _ = pd.read_pickle(cache_files[0])
else:
    data = pd.read_csv(ROOT / "data/n2_dataset.csv", index_col=0, parse_dates=True)
    data.pop("^NSEI")
    data.columns = data.columns.str.removesuffix(".NS")
    px = data.loc[:, data.notna().mean() >= 0.98].ffill(limit=3).dropna()

pairs = pd.read_csv(folder / "step2_selected_pairs.csv")
t = pd.read_csv(folder / "step7_trades_N2.csv")
r = np.zeros(len(px))
for x in t.itertuples():
    row = pairs[(pairs.Win == x.window) & (pairs.Pair == x.pair) & pairs.in_v2].iloc[0]
    i, j = x.entry_idx, x.exit_idx
    spread = np.log(px[row.A]) - row.beta * np.log(px[row.B])
    v = spread.iloc[i : j + 1].diff().fillna(0).to_numpy() * x.direction * x.size / (1 + row.beta)
    v[[0, -1]] -= 0.001 * x.size
    np.testing.assert_allclose(v.sum(), x.net, atol=1e-12)
    r[i : j + 1] += v / 10

for col in ["entry", "exit"]:
    t[col + "_date"] = px.index[t[col + "_idx"]]
t.to_csv(ROOT / "results/N2_trades_dated.csv", index=False)

d = pd.Series(r[504:], index=px.index[504:], name="daily_return")
eq = (1 + d).cumprod()
pd.concat([d, eq.rename("equity")], axis=1).to_csv(ROOT / "results/daily.csv")

stats = pd.read_csv(folder / "step9_performance.csv")
n = stats[stats.Strategy.str.startswith("N2 ")].iloc[0]
for k, v in [
    ("CumRet%", 100 * (eq.iloc[-1] - 1)),
    ("Sharpe", d.mean() / d.std(ddof=0) * np.sqrt(252)),
    ("MaxDD%", 100 * (1 - eq / eq.cummax()).max()),
]:
    print(k, v)
    assert round(v, 3) == n[k]
print("Spread PnL, daily equity, and summary metrics match results/step_outputs/.")
