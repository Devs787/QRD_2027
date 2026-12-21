from pathlib import Path
import pandas as pd
data=pd.read_csv('../../../data/drive_n2/n2_dataset.csv',index_col=0,parse_dates=True)
idx=data.pop('^NSEI')
data.columns=data.columns.str.removesuffix('.NS')
px=data.loc[:,data.notna().mean()>=.98].ffill(limit=3).dropna()
idx=idx.reindex(px.index).ffill()
assert idx.notna().all()
Path('data_cache').mkdir(exist_ok=True)
pd.to_pickle((px,idx),'data_cache/india20_2014-01-01_2026-12-16.pkl')
