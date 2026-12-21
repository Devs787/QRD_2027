"""Post-run identification only. Never imported by the predictive runner."""
from pathlib import Path
import json
import yaml
import pandas as pd
import numpy as np
from n2_components import boot_ci
cfg=yaml.safe_load(Path('configs/n2_recovered.yaml').read_text())
root=Path(cfg['out_dir'])
t=cfg['trade']
c=cfg['features']
p=np.log(pd.read_csv(cfg['data']['cache'],index_col=0))
reg=pd.read_csv(root/'regimes.csv',index_col=0).regime
windows=pd.read_csv('data/drive_n2/windows.csv')
pairs=pd.read_csv(root/'pairs.csv')
events=[]
paths=[]
for pair in pairs[pairs.in_v2].itertuples():
    w=windows.iloc[pair.window]
    s=p[pair.A+'.NS']-pair.beta*p[pair.B+'.NS']-pair.intercept
    z=(s-s.rolling(c['z_window']).mean())/s.rolling(c['z_window']).std()
    end=p.index.get_loc(w.evaluation_end)
    for i in range(p.index.get_loc(w.evaluation_start),min(end+1,len(p)-1)):
        if not t['z_entry']<abs(z.iloc[i])<t['z_stop']:
            continue
        sign=-np.sign(z.iloc[i])
        j=i+1
        while True:
            if abs(z.iloc[j])<t['z_exit']: exit_type='take-profit'; break
            if abs(z.iloc[j])>=t['z_stop']: exit_type='stop-loss'; break
            if j-i>=t['max_hold']: exit_type='time-stop'; break
            if j>=end: exit_type='window-end'; break
            j+=1
        path=sign*s.iloc[i:j+1].diff().fillna(0)/(1+pair.beta)
        path.iloc[[0,-1]]-=t['c_leg']
        events.append(dict(window=pair.window,pair=pair.A+'/'+pair.B,entry=p.index[i],exit=p.index[j],
            regime=reg.iloc[i],exit_reason=exit_type,unit_net_bp=path.sum()*1e4))
        paths.append(path)
all_events=pd.DataFrame(events)
all_events.to_csv(root/'possible_entries.csv',index=False)
# Invert printed size and net bp rounding only after all hypothetical paths are computed.
ref=json.loads(Path('N2_workspace/reference/targets.json').read_text())
found=[]
for row in ref['trades']:
    subset=all_events[(all_events.window==row['window']) & (all_events.regime==row['regime']) &
                      (all_events.exit_reason==row['exit_reason'].lower())]
    for i,e in subset.iterrows():
        b=e.unit_net_bp
        if not b: continue
        lo,hi=sorted([(row['net_bp']+r)/b for r in (-.005,.005)])
        limit=cfg['regime']['risk_multiplier'][e.regime.lower()]
        lo=max(lo,t['w_min']*limit,row['size']-.005)
        hi=min(hi,limit,row['size']+.005)
        if lo<=hi:
            found.append(dict(**e.to_dict(),size_low=lo,size_high=hi,paper_net_bp=row['net_bp'],path_index=i))
matches=pd.DataFrame(found)
matches.to_csv(root/'inferred_matches.csv',index=False)
print(matches.to_string(index=False))
if len(matches)==len(ref['trades']) and matches.window.nunique()==len(matches):
    # Midpoint of the feasible interval is an estimate, not an observed execution.
    daily=pd.Series(0.,index=p.loc[windows.iloc[0].evaluation_start:].index)
    for e in matches.itertuples():
        path=paths[e.path_index]*(e.size_low+e.size_high)/2/t['max_slots']
        daily.loc[path.index]+=path
    daily.to_csv(root/'conditional_replay_daily.csv',header=['inferred_return'])
    a=daily.to_numpy()
    equity=(1+a).cumprod()
    ci=boot_ci(a,cfg['bootstrap_reps'],cfg['bootstrap_block'],cfg['seed'])
    costs=100*t['c_leg']*(matches.size_low+matches.size_high).sum()/t['max_slots']
    metrics=dict(cum_return_pct=100*(equity[-1]-1),cagr_pct=100*(equity[-1]**(252/len(a))-1),
                 ann_vol_pct=100*a.std()*np.sqrt(252),sharpe=a.mean()/a.std()*np.sqrt(252),
                 max_dd_pct=100*(1-equity/np.maximum.accumulate(equity)).max(),n_trades=len(matches),
                 win_rate_pct=100*(matches.unit_net_bp>0).mean(),tx_costs_pct=costs,
                 gross_return_pct=100*a.sum()+costs,sharpe_ci=list(ci))
    print(metrics)
    (root/'conditional_replay.json').write_text(json.dumps(metrics,indent=2))
    actual=json.loads((root/'n2_verification.json').read_text())['portfolio']
    comparison=[]
    for metric,value in ref['portfolio'].items():
        values=value if isinstance(value,list) else [value]
        for i,target in enumerate(values):
            digits=len(str(target).partition('.')[2])
            a,b=[m[metric][i] if isinstance(value,list) else m[metric] for m in (actual,metrics)]
            label=metric+([' lower',' upper'][i] if isinstance(value,list) else '')
            comparison.append([label,target,a,b,round(b,digits)==target])
    pd.DataFrame(comparison,columns=['Metric','Paper','Independent backtest','Conditional replay using Table VII','Replay matches printed precision']).to_csv(root/'portfolio_comparison.csv',index=False)
