from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data/n2_dataset.csv", index_col=0, parse_dates=True)
idx = data.pop("^NSEI")
data.columns = data.columns.str.removesuffix(".NS")
px = data.loc[:, data.notna().mean() >= 0.98].ffill(limit=3).dropna()
idx = idx.reindex(px.index).ffill()
assert idx.notna().all()
cache_dir = ROOT / "data/cache"
cache_dir.mkdir(exist_ok=True)
pd.to_pickle((px, idx), cache_dir / "india20_2014-01-01_2026-12-16.pkl")
