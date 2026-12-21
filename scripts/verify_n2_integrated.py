"""Compare regenerated outputs with v2 first, then diagnose paper differences offline."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
cfg=yaml.safe_load(Path('configs/n2_integrated.yaml').read_text())
out=Path(cfg['out_dir'])
src=Path('results/RAC-SPT/model_records')
def read(folder,name):
    return pd.read_csv(folder/(name+'.csv'))
def same(a,b):
    pd.testing.assert_frame_equal(a.reset_index(drop=True),b.reset_index(drop=True),rtol=1e-9,atol=1e-12)
for name in ('calibration','forecast_history'):
    fresh=read(out,name)
    same(fresh,read(src,name))
    print(name,len(fresh),'rows agree with supplied script')
models=read(out,'models')
same(models,read(src,'reference_widths').rename(columns={'Window':'window'})[models.columns])
signals=read(out,'decision_trace')
ref=read(src,'decision_trace').rename(columns={'n2_size':'size'})
same(signals[ref.columns.drop('raw_size')],ref.drop(columns='raw_size'))
trades=read(out,'n2_trades')
actual=json.loads((out/'n2_verification.json').read_text())
daily=read(out,'daily')['return']
np.testing.assert_allclose(daily.sum(),trades.net_bp.sum()/1e4/cfg['trade']['max_slots'])
np.testing.assert_allclose(((1+daily).prod()-1)*100,actual['portfolio']['cum_return_pct'])
print(len(models),'model summaries and',len(signals),'decisions agree. Trade ledger reconciles.')
paper=json.loads(Path('reference/targets.json').read_text())
rows=[]
for section in ('screening','forecast','regime','conformal','selective','portfolio'):
    for k,target in paper[section].items():
        v=actual[section][k]
        entries=zip([' lower',' upper'],target,v) if isinstance(v,list) else [('',target,v)]
        for suffix,t,x in entries:
            status='within limit' if k=='max_shortfall_pp' and x<=t else ('match' if round(x,len(str(t).partition('.')[2]))==t else 'different')
            rows.append([section,k+suffix,t,x,status])
pd.DataFrame(rows,columns=['Stage','Metric','Paper','Backtest','Status']).to_csv(out/'comparison.csv',index=False)
# Table VII inverse estimates are used only in this post-run diagnostic.
inferred=read(Path('results/N2/experiments/recovered'),'inferred_matches')
audit=signals[signals.accepted].merge(inferred,left_on=['window','pair','date'],right_on=['window','pair','entry'],how='left',suffixes=('','_paper'))
for i,r in audit.iterrows():
    if pd.isna(r.size_high):
        continue
    multiplier=cfg['regime']['risk_multiplier'][r.regime.lower()]
    if r.size_high>=multiplier or r.size_low<=multiplier*cfg['trade']['w_min']:
        continue
    # Narrowest compatible interval gives the largest possible conservative edge.
    width=multiplier*r.reference_width/r.size_high
    correction=(width-(r.q_high-r.q_low))/2
    edge=1e4*((r.q_low if r.direction>0 else -r.q_high)-correction)
    audit.loc[i,'min_required_width_bp']=width*1e4
    audit.loc[i,'max_edge_at_inferred_size_bp']=edge
    audit.loc[i,'clears_cost_at_inferred_size']=edge>r.threshold_bp
cols=['date','pair','lower_bound_bp','threshold_bp','size','size_low','size_high','min_required_width_bp','max_edge_at_inferred_size_bp','clears_cost_at_inferred_size']
audit[cols].to_csv(out/'gate_diagnostic.csv',index=False)
print(audit[cols].to_string(index=False))
