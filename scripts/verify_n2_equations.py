"""Independent post-run checks. Only the last section reads the paper values."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--config',default='configs/n2_equations.yaml')
cfg=yaml.safe_load(Path(parser.parse_args().config).read_text())
out=Path(cfg['out_dir'])
def read(name):
    return pd.read_csv(out/(name+'.csv'))
c,t,f=cfg['conformal'],cfg['trade'],cfg['features']
x=np.log(pd.read_csv(cfg['data']['cache'],index_col=0))
pairs,cal,conf,sig,ledger,daily=map(read,['pairs','calibration','intervals','signals','n2_trades','daily'])
res=json.loads((out/'n2_verification.json').read_text())
check=np.testing.assert_allclose
check(cal.score,np.maximum(cal.q_low-cal.y,cal.y-cal.q_high),atol=1e-12)
check(conf.lower,conf.q_low-conf.correction,atol=1e-12)
check(conf.upper,conf.q_high+conf.correction,atol=1e-12)
check(conf.width,conf.upper-conf.lower,atol=1e-12)
empty=conf.loc[conf.width<=0]
if len(empty):
    empty.to_csv(out/'empty_intervals.csv',index=False)
    print('WARNING: empty conformal sets:',len(empty), 'Raw signed widths are invalid for MPIW.')
    assert not empty.selected.any() or not (empty.selected & (empty.z.abs()>t['z_entry'])).any(), 'Empty set at trade decision'
    assert not empty.covered.any()
h=f['horizon']
pnl=pd.Series(0.,index=daily.Date)
for pair in pairs.itertuples():
    name=pair.A+'/'+pair.B
    rows=conf[(conf.window==pair.window)&(conf.pair==name)]
    a,b=x[pair.A+'.NS'],x[pair.B+'.NS']
    end=x.index.get_loc(rows.date.iloc[0])
    form=slice(end-cfg['windows']['formation_days'],end)
    beta,intercept=np.polyfit(b.iloc[form],a.iloc[form],1)
    check([pair.beta,pair.intercept],[beta,intercept],atol=1e-10)
    spread=a-beta*b-intercept
    scale=1+abs(beta) if f.get('normalize_target',False) else 1
    check(rows.y,(spread.shift(-h)-spread).loc[rows.date]/scale,atol=1e-10)
    rolling=spread.rolling(f['z_window'])
    check(rows.z,((spread-rolling.mean())/rolling.std()).loc[rows.date],atol=1e-8)
    scores=cal.loc[cal.window==pair.window,'score'].tolist()
    grouped=cfg['calibration_mode']=='regime_pool'
    if grouped:
        labels=read('regimes').set_index('Date').regime
        origins=labels.loc[cal.loc[cal.window==pair.window,'date']].tolist()
    shared=cfg['calibration_mode']=='v2_shared'
    alpha=dict.fromkeys(['all'] if shared else rows.regime,c['alpha'])
    for i,r in enumerate(rows.itertuples()):
        if i>=c['update_delay']:
            prev=rows.iloc[i-c['update_delay']]
            scores.append(max(prev.q_low-prev.y,prev.y-prev.q_high))
            miss=int(not prev.lower<=prev.y<=prev.upper)
            if grouped: origins.append(prev.regime)
            key='all' if shared else prev.regime
            alpha[key]=np.clip(alpha[key]+c['gamma']*(c['alpha']-miss),c['alpha_min'],c['alpha_max'])
        if grouped:
            local=[v for v,g in zip(scores,origins) if g==r.regime]
            fallback=len(local)<c['n_min_regime']
            pool=(scores if fallback else local)[-c['cal_window']:]
            assert r.n_scores==len(pool) and r.pool==('all' if fallback else r.regime)
            check(r.alpha,c['alpha'] if fallback else alpha[r.regime])
            level=c['alpha'] if fallback else alpha[r.regime]
            rank=int(np.ceil((len(pool)+1)*(1-level)))
            check(r.correction,sorted(pool)[rank-1],atol=1e-12)
        else:
            check(r.alpha,alpha['all' if shared else r.regime])
            check(r.correction,np.quantile(scores[-c['cal_window']:],1-r.alpha),atol=1e-12)
    for s in sig[(sig.window==pair.window)&(sig.pair==name)].itertuples():
        r=rows[rows.date==s.date].iloc[0]
        edge=(r.lower if r.z<0 else -r.upper)*scale/(1+abs(beta))
        check(s.lower_bound_bp,1e4*edge,atol=1e-8)
        assert abs(r.z)>t['z_entry'] and s.accepted==(edge>2*t['c_leg']+t['safety_margin'])
        if not s.accepted:
            continue
        size=np.clip(r.reference_width/(r.width+t['epsilon']),t['w_min'],1)*cfg['regime']['risk_multiplier'][r.regime.lower()]
        check(size,s.size)
        trade,=ledger[(ledger.entry==s.date)&(ledger.pair==name)].to_dict('records')
        path=spread.loc[s.date:trade['exit']].diff().fillna(0)*size*s.direction/(1+abs(beta))
        path.iloc[[0,-1]]-=size*t['c_leg']
        check(trade['net_bp'],path.sum()*1e4,atol=1e-8)
        pnl.loc[path.index]+=path/t['max_slots']
check(pnl,daily['return'],atol=1e-12)
check(res['portfolio']['cum_return_pct'],100*((1+pnl).prod()-1))
print('Verified OLS, spread targets, delayed updates, bounds, sizing, trade and daily returns.')
print(len(conf),'pair-days,',len(sig),'signals,',len(ledger),'trades,',len(pnl),'portfolio days.')

# Published percentages are comparison data only.
paper=json.loads(Path('reference/targets.json').read_text())
bridge=json.loads(Path('results/N2/experiments/bridge/n2_verification.json').read_text())
records=[]
for section in ['screening','forecast','regime','conformal','selective','portfolio']:
    for key,ref in paper[section].items():
        if key=='max_shortfall_pp': # published monitoring limit
            continue
        records.append([section,key,ref,bridge[section][key],res[section][key]])
pd.DataFrame(records,columns=['Section','Metric','Paper','Previous bridge','Equation run']).to_csv(out/'comparison.csv',index=False)
checks=[]
for regime,g in conf.groupby('regime'):
    target=paper['conformal'][regime+'_pct']
    n=len(g)
    hits=np.arange(n+1)
    rates=hits*100/n
    j=np.searchsorted(rates,target)
    checks.append([regime,n,int(g.covered.sum()),target,j-1,rates[j-1],j,rates[j],bool((rates.round(1)==target).any())])
table=pd.DataFrame(checks,columns=['Regime','Count','Covered','Paper pct','Lower hits','Lower pct','Upper hits','Upper pct','Possible at 1 decimal'])
table.to_csv(out/'coverage_check.csv',index=False)
print(table.to_string(index=False))

# Check denominator compatibility, without changing predictions or fitting parameters.
from itertools import product
prior=pd.read_csv('results/N2/experiments/bridge/intervals.csv')
possible=[]
for label,frame in [('Current equation run',conf),('Previous bridge',prior)]:
    counts=frame.groupby('regime').size()
    hit_sets=[]
    for name,n in counts.items():
        hits=np.arange(n+1)
        hit_sets.append(hits[(100*hits/n).round(1)==paper['conformal'][name+'_pct']])
    joint=[h for h in product(*hit_sets) if round(100*sum(h)/len(frame),1)==paper['conformal']['picp_pct']]
    possible.append([label,frame.groupby(['window','pair']).ngroups,len(frame),*counts.tolist(),len(joint)])
pd.DataFrame(possible,columns=['Sample','Pair windows','Pair days',*counts.index,'Compatible aggregate count combinations']).to_csv(out/'samples.csv',index=False)
print(possible)
