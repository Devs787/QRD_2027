"""Post-run comparison. Reference values never enter the backtest."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

base=Path('results/N2/experiments/bridge')
read=lambda path:json.loads(path.read_text())
paper=read(Path('reference/targets.json'))
paths={'Parameter transfer only':base.parent/'n2_old_v2_params','V2 global':base/'global',
       'Old regime updates':base,'Bear ratio sensitivity':base/'bear_ratio'}
data={label:read(path/'n2_verification.json') for label,path in paths.items()}
for label,path in list(paths.items())[1:]:
    d=data[label]
    s=pd.read_csv(path/'signals.csv')
    t=pd.read_csv(path/'n2_trades.csv')
    daily=pd.read_csv(path/'daily.csv')['return']
    assert s.accepted.sum()==len(t)==d['portfolio']['n_trades']
    np.testing.assert_allclose(daily.sum(),t.net_bp.sum()/1e5,atol=1e-12)
    np.testing.assert_allclose(((1+daily).prod()-1)*100,d['portfolio']['cum_return_pct'])
    assert (s.lower_bound_bp>22).equals(s.accepted)
    assert (t.entry==s.loc[s.accepted,'date'].reset_index(drop=True)).all()
    assert len(daily)==2691
orig=pd.read_csv('results/RAC-SPT/verification/daily.csv')
np.testing.assert_allclose(orig.daily_return,pd.read_csv(base/'global/daily.csv')['return'],atol=1e-12)
rows=[]
for group in ('screening','forecast','regime','conformal','selective','portfolio'):
    for key,target in paper[group].items():
        for i,v in enumerate(target if isinstance(target,list) else [target]):
            vals=[d[group][key][i] if isinstance(target,list) else d[group][key] for d in data.values()]
            digits=len(str(v).partition('.')[2])
            metric=key+([' lower',' upper'][i] if isinstance(target,list) else '')
            rows.append([group,metric,v,*vals,round(vals[2],digits)==v])
table=pd.DataFrame(rows,columns=['Stage','Metric','Paper',*paths,'Primary matches paper rounding'])
table.to_csv(base/'comparison.csv',index=False)
print(table.groupby('Stage')['Primary matches paper rounding'].agg(['sum','count']))
print('Daily returns and gates verified. Global daily series agrees with supplied v2.')
trades=[]
for name,d in [('Paper',paper),*list(data.items())[1:]]:
    for i,row in enumerate(d['trades'],1):
        trades.append(dict(source=name,sequence=i,**row))
pd.DataFrame(trades).to_csv(base/'trade_comparison.csv',index=False)
