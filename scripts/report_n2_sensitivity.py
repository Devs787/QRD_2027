"""Verify each old-runner scenario and only then compare to paper values."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from n2_sensitivity import ROOT,CASES

paper=json.loads(Path('N2_workspace/reference/targets.json').read_text())
rows=[]
trade_rows=[]
all_metrics=[]
def summary(name,record):
    row={'scenario':name}
    for part in ('forecast','conformal','selective','portfolio'):
        row.update(record[part])
    return row
rows.append(summary('Paper',paper))
for name,overrides in CASES.items():
    folder=ROOT/name
    d=json.loads((folder/'n2_verification.json').read_text())
    if name=='baseline':
        prior=json.loads(Path('results/n2_recovered/n2_verification.json').read_text())
        assert d==prior
    with (folder/'verification.txt').open('w') as log:
        subprocess.run([sys.executable,'scripts/verify_n2_equations.py','--config',str(folder/'config.yaml')],stdout=log,check=True)
    row=summary(name,d)
    invalid=(pd.read_csv(folder/'intervals.csv').width<=0).sum()
    row['empty_intervals']=invalid
    if invalid:
        row['mpiw_bp']=np.nan
    row['change']=json.dumps(overrides)
    row['units']='normalized' if name=='normalized' else 'raw spread'
    rows.append(row)
    trade_rows.extend(dict(scenario=name,**trade) for trade in d['trades'])
    for group in ('screening','forecast','regime','conformal','selective','portfolio'):
        for key,target in paper[group].items():
            if key=='mpiw_bp' and invalid:
                all_metrics.append([name,group,key,target,np.nan,False])
                continue
            value=d[group][key]
            if isinstance(target,list):
                values=zip([' lower',' upper'],target,value)
            else:
                values=[('',target,value)]
            for suffix,goal,actual in values:
                prec=len(str(goal).partition('.')[2])
                matches=actual<=goal if key=='max_shortfall_pp' else round(actual,prec)==goal
                all_metrics.append([name,group,key+suffix,goal,actual,matches])
    print(name,'verified',flush=True)
table=pd.DataFrame(rows)
table.to_csv(ROOT/'results.csv',index=False)
pd.DataFrame(trade_rows).to_csv(ROOT/'trades.csv',index=False)
detail=pd.DataFrame(all_metrics,columns=['scenario','section','metric','paper','observed','matches_or_within_limit'])
detail.to_csv(ROOT/'metrics.csv',index=False)
cols=['scenario','empty_intervals','mae_bp','picp_pct','mpiw_bp','candidates','executed','win_rate_pct','cum_return_pct','sharpe','max_dd_pct']
table[cols].round(4).to_csv(ROOT/'summary.csv',index=False)
print(table[cols].round(4).to_string(index=False))
print('Fully matching runs:',detail.groupby('scenario').matches_or_within_limit.all().loc[lambda x:x].index.tolist())
