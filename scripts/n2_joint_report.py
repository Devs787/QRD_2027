"""Only this post-run comparison reads published metrics and inferred dates."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
root=Path('results/N2/experiments/joint')
d=pd.read_csv(root/'runs.csv')
assert d.run.is_unique and len(d)==162
ledger=pd.read_csv(root/'trades.csv')
paper=json.loads(Path('reference/targets.json').read_text())
inferred=pd.read_csv('results/N2/experiments/recovered/inferred_matches.csv')
targets={'coverage_pct':paper['conformal']['picp_pct'],'mpiw_bp':int(paper['conformal']['mpiw_bp']),
         'candidates':paper['selective']['candidates']}
for key,column in zip(['n_trades','win_rate_pct','cum_return_pct','sharpe','max_dd_pct','ann_vol_pct','tx_costs_pct','cagr_pct','gross_return_pct'],
                      ['Trades','WinRate%','CumRet%','Sharpe','MaxDD%','Vol%','Costs%','CAGR%','BeforeCosts%']):
    targets[column]=paper['portfolio'][key]
flags=[]
for col,v in targets.items():
    digits=len(str(v).partition('.')[2])
    d['matches_'+col]=d[col].round(digits)==v
    flags.append('matches_'+col)
d['eligible']=d.empty_intervals==0
d['all_metrics']=d[flags].all(axis=1)&d.eligible
d['same_inferred_dates']=False
d['same_published_trades']=False
for i,r in d.iterrows():
    g=ledger[ledger.run==r.run].sort_values('entry')
    assert len(g)==r.Trades
    if len(g)!=len(paper['trades']): continue
    d.loc[i,'same_inferred_dates']=list(zip(g.pair,g.entry,g.exit))==list(zip(inferred.pair,inferred.entry,inferred.exit))
    d.loc[i,'same_published_trades']=all(x.window==y['window'] and x.regime==y['regime'] and x.reason==y['exit_reason'].lower()
        and round(x.size,2)==y['size'] and round(x.net_bp,2)==y['net_bp'] for x,y in zip(g.itertuples(),paper['trades']))
d.to_csv(root/'comparison.csv',index=False)
valid=d[d.eligible]
print('Runs, eligible:',len(d),len(valid))
print(valid[flags+['same_inferred_dates','same_published_trades','all_metrics']].sum())
cols=['run',*targets.keys()]
summary=[dict(run='Paper',**targets)]
for model in ('old','v2'):
    res=json.loads((root/model/'n2_verification.json').read_text())
    key=f'{model}_regime_pool_63_0.02_0.5'
    r=d[d.run==key].iloc[0]
    assert r.Trades==res['portfolio']['n_trades']
    summary.append(r[cols].to_dict())
pd.DataFrame(summary).to_csv(root/'summary.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False))
print('Range of coverage:',valid.coverage_pct.min(),valid.coverage_pct.max())
print('Joint signal and trade counts:',(valid.matches_candidates&valid.matches_Trades).sum())
print('Unique ledgers across eligible runs:',len({tuple(ledger.loc[ledger.run==name,'entry']) for name in valid.run}))
