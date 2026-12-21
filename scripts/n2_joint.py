"""Combined sensitivity runs. No paper targets or historical trades used for fitting."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
from n2_sensitivity import BASE,bridge,load_market,DataCfg,SimpleNamespace,build_n2_windows

ROOT=Path('results/N2/experiments/joint')
MODES=['regime_pool','separate','v2_shared']
def config(features,mode,window,gamma,width):
    cfg=deepcopy(BASE)
    cfg['features'].update(normalize_target=True,v2_predictors=features=='v2')
    cfg['calibration_mode']=mode
    cfg['conformal'].update(cal_window=window,gamma=gamma)
    cfg['trade']['w_ref_quantile']=width
    return cfg

def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    m=load_market(SimpleNamespace(name=BASE['name'],data=DataCfg(**BASE['data'])))
    prices=m.panel.loc[BASE['data']['start']:BASE['data']['end'],BASE['data']['tickers']]
    wins=build_n2_windows(len(prices),BASE['windows'])
    records=[]
    ledger=[]
    for feature in ('old','v2'):
        init=config(feature,'regime_pool',63,.02,.5)
        fitted,reg=bridge.fit_windows(init,prices,m.index.loc[prices.index],wins)
        for mode,window,gamma in product(MODES,[63,126,1500],[.005,.01,.02]):
            runs=deepcopy(fitted)
            cfg=config(feature,mode,window,gamma,.5)
            args=bridge.settings(cfg)
            cover=[];widths=[]
            for w in runs:
                if not w['ok']:continue
                cal=w['calibration']
                correction=bridge.v2.conformal_q(cal.score.to_numpy(),args.alpha_v2)
                w['widths']=cal.q_high-cal.q_low+2*correction
                for pr in w['pairs_data']:
                    q=bridge.calibrate(pr,args,mode)
                    pr['qc']=q
                    lo,hi=pr['lo']-q,pr['hi']+q
                    y=pr['y']; valid=np.isfinite(y)
                    cover.extend(((lo<=y)&(y<=hi))[valid])
                    widths.extend((hi-lo)[valid])
            for width in [.25,.5,.75]:
                name=f'{feature}_{mode}_{window}_{gamma}_{width}'
                for w in runs:
                    if not w['ok']:continue
                    ref=np.quantile(w['widths'],width)
                    for pr in w['pairs_data']:pr['wref']=ref
                port,trades,sig=bridge.v2.simulate('N2',runs,len(reg),args)
                perf=bridge.v2.perf(port,trades,wins[0].trade_start,len(reg),args.max_pairs)
                np.testing.assert_allclose(port.sum(),sum(t['net'] for t in trades)/args.max_pairs,atol=1e-12)
                invalid=int((np.asarray(widths)<=0).sum())
                records.append(dict(run=name,features=feature,mode=mode,window=window,gamma=gamma,
                    reference_quantile=width,coverage_pct=100*np.mean(cover),empty_intervals=invalid,
                    mpiw_bp=1e4*np.mean(widths) if not invalid else np.nan,candidates=len(sig),**perf))
                for t in trades:
                    ledger.append(dict(run=name,window=t['window'],pair=t['pair'],entry=reg.index[t['entry_idx']].date(),
                        exit=reg.index[t['exit_idx']].date(),size=t['size'],regime=t['regime'],reason=t['reason'],net_bp=1e4*t['net']))
                if mode=='regime_pool' and window==63 and gamma==.02 and width==.5:
                    cfg['out_dir']=str(ROOT/feature)
                    dest=Path(cfg['out_dir']);dest.mkdir(exist_ok=True)
                    (dest/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
                    d=bridge.evaluate(cfg,args,runs,reg)
                    np.testing.assert_allclose(d['portfolio']['cum_return_pct'],perf['CumRet%'])
                    (dest/'n2_verification.json').write_text(json.dumps(d,indent=2))
                    pd.DataFrame(d['trades']).to_csv(dest/'n2_trades.csv',index=False)
            pd.DataFrame(records).to_csv(ROOT/'runs.csv',index=False)
            pd.DataFrame(ledger).to_csv(ROOT/'trades.csv',index=False)
        print(feature,len(records),flush=True)
if __name__=='__main__':main()
