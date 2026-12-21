"""Independently replay prices, interval updates, decisions, weights and daily P&L."""
from pathlib import Path
import json
import yaml
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
cfg = yaml.safe_load((root/'run.yaml').read_text())
out = root/'rerun'
t, c, f = cfg['trade'], cfg['conformal'], cfg['features']
prices = np.log(pd.read_csv(root/cfg['data']['cache'], index_col=0))
trace = pd.read_csv(out/'equations.csv')
trades = pd.read_csv(out/'n2_trades.csv')
summary = json.loads((out/'n2_verification.json').read_text())
daily = pd.read_csv(out/'daily.csv',index_col=0)['return']
replay = daily * 0
entries = []
check = np.testing.assert_allclose
for (win,a,b), group in trace.groupby(['window','a','b']):
    g = group.set_index('date')
    start = prices.index.get_loc(g.index[0])
    form = prices.iloc[start-cfg['windows']['formation_days']:start]
    beta, intercept = np.polyfit(form[b],form[a],1)
    check(g.beta,beta)
    check(g.intercept,intercept)
    s = prices[a]-beta*prices[b]-intercept
    roll = s.rolling(f['z_window'])
    check(g.spread,s.loc[g.index],atol=1e-11)
    check(g.z,((s-roll.mean())/roll.std()).loc[g.index],atol=1e-8)
    check(g.realized,g.spread.shift(-f['horizon'])-g.spread,atol=1e-11)
    check(g.lower,g.ql-g.adjustment,atol=1e-12)
    check(g.upper,g.qh+g.adjustment,atol=1e-12)
    check(g.width,g.upper-g.lower,atol=1e-12)
    check(g.hurdle,(2*t['c_leg']+t['safety_margin'])*(1+abs(beta)))
    alpha = dict.fromkeys(g.regime,c['alpha'])
    for i,r in enumerate(g.itertuples()):
        if i>=c['update_delay']:
            prev = g.iloc[i-c['update_delay']]
            miss = int(not prev.lower<=prev.realized<=prev.upper)
            alpha[prev.regime] = np.clip(alpha[prev.regime]+c['gamma']*(c['alpha']-miss),c['alpha_min'],c['alpha_max'])
        check(r.alpha,alpha[r.regime])
        if r.open_position or i==len(g)-1:
            continue
        long = r.z < -t['z_entry'] and r.lower>r.hurdle
        short = r.z > t['z_entry'] and r.upper < -r.hurdle
        if not (long or short):
            continue
        pair = a+'-'+b
        entries.append((pair,r.Index))
        trade, = trades[(trades.pair==pair)&(trades.entry==r.Index)].to_dict('records')
        size = np.clip(r.reference_width/(r.width+1e-8),t['w_min'],1)*cfg['regime']['risk_multiplier'][r.regime.lower()]
        check(trade['size'],size)
        sign = 1 if long else -1
        assert trade['side']==('LONG' if long else 'SHORT')
        j = i+1
        while j<len(g)-1 and j-i<t['max_hold'] and sign*g.z.iloc[j]<-t['z_exit'] and abs(g.z.iloc[j])<t['z_stop']:
            j+=1
        assert trade['exit']==g.index[j]
        path = s.loc[r.Index:g.index[j]].diff().fillna(0)*sign/(1+abs(beta))
        path.iloc[[0,-1]] -= t['c_leg']
        check(trade['net_bp'],path.sum()*1e4,atol=1e-8)
        replay.loc[path.index] += path*size/t['max_slots']
assert len(entries)==len(trades)
check(replay,daily,atol=1e-12)
check(((1+replay).prod()-1)*100,summary['portfolio']['cum_return_pct'])
print(f'Checked {len(trace)} forecasts, {len(entries)} trades and {len(daily)} daily returns.')
# Paper figures are consulted only after checking the independent run.
paper = json.loads((root/'reference/targets.json').read_text())
def contribution(delta):
    return sum(min(1,x['size']+delta)*(x['net_bp']+delta) for x in paper['trades'])/(100*t['max_slots'])
print('Table VII simple net contribution (%) assuming pre-sizing net bp and equal slots:',contribution(0))
print('Range allowing rounding to two decimal places:',contribution(-.005),contribution(.005))
print('Reported compounded return (%):',paper['portfolio']['cum_return_pct'])
# For simple daily returns r > -1, log(1+r) <= r.
print('Compounded upper bound (%) if daily contributions sum to the trade ledger:',100*np.expm1(contribution(.005)/100))
