from pathlib import Path
from itertools import combinations
import pandas as pd
import numpy as np
import json,yaml
base=Path('data/drive_n2')
out=Path('results/N2/experiments/drive')
x=pd.read_csv(base/'n2_dataset.csv',index_col=0)
old=pd.read_csv('data/raw/n2_panel.csv',index_col=0).join(pd.read_csv('data/raw/n2_panel_index.csv',index_col=0))
pd.testing.assert_frame_equal(x,old,check_exact=True)
print('Drive and previous panel match exactly including missing values.')
cfg=yaml.safe_load(Path('configs/n2_drive.yaml').read_text())['windows']
windows=pd.read_csv(base/'windows.csv')
pairs=pd.read_csv(base/'unfiltered_pairs.csv')
stocks=np.log(x.drop(columns='^NSEI'))
records=[]
for i,w in windows.iterrows():
    start=i*cfg['step_days']
    stop=start+cfg['formation_days']
    end=min(stop+cfg['trading_days'],len(x))
    assert [x.index[j] for j in (start,stop-1,stop,end-1)]==list(w.iloc[:4])
    assert end-stop==w.evaluation_days
    block=stocks.iloc[start:stop]
    cor=block.diff().corr()
    for a,b in combinations(block.columns,2):
        beta,intercept=np.polyfit(block[b],block[a],1)
        records.append([w.evaluation_start,a.removesuffix('.NS'),b.removesuffix('.NS'),cor.loc[a,b],intercept,beta,block[a].iloc[-1]-intercept-beta*block[b].iloc[-1]])
computed=pd.DataFrame(records,columns=pairs.columns)
keys=list(pairs.columns[:3])
given=pairs.set_index(keys).sort_index()
calc=computed.set_index(keys).sort_index()
assert given.index.equals(calc.index)
delta=(given-calc).abs()
print('Window count',len(windows),'Pair rows',len(calc),'max absolute errors',delta.max().to_dict())
delta.max().to_csv(out/'pair_check.csv',header=['max_absolute_error'])
assert delta.max().max()<1e-8
if (out/'n2_verification.json').exists():
    res=json.loads((out/'n2_verification.json').read_text())
    oldres=json.loads(Path('results/N2/experiments/reproduction/n2_verification.json').read_text())
    assert {k:v for k,v in res.items() if k!='data'}=={k:v for k,v in oldres.items() if k!='data'}
    for name in ['windows','daily','signals','n2_trades','equations']:
        file=name+'.csv'
        assert (out/file).read_bytes()==(Path('results/N2/experiments/reproduction')/file).read_bytes()
    print('All summary metrics, trade records, signals, windows, forecasts and daily returns match the previous backtest.')
