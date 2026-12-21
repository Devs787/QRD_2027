"""One-factor tests of the recovered old script. No targets or trade labels used."""
from copy import deepcopy
from pathlib import Path
import json
import pandas as pd
import yaml
import numpy as np
import n2_bridge as bridge
from run_n2_paper import DataCfg, load_market, build_n2_windows, SimpleNamespace

ROOT=Path('results/N2/experiments/sensitivity')
BASE=yaml.safe_load(Path('configs/n2_recovered.yaml').read_text())
# Keep nominal miscoverage constant when testing alternative base quantiles.
CASES={
    'baseline':{},
    'window_63':{'conformal.cal_window':63},
    'window_252':{'conformal.cal_window':252},
    'window_1500':{'conformal.cal_window':1500},
    'shared_scores':{'calibration_mode':'separate'},
    'shared_alpha_scores':{'calibration_mode':'v2_shared'},
    'gamma_zero':{'conformal.gamma':0.0},
    'gamma_half':{'conformal.gamma':.005},
    'gamma_double':{'conformal.gamma':.02},
    'min_group_15':{'conformal.n_min_regime':15},
    'min_group_60':{'conformal.n_min_regime':60},
    'width_q25':{'trade.w_ref_quantile':.25},
    'width_q75':{'trade.w_ref_quantile':.75},
    'normalized':{'features.normalize_target':True},
    'quantiles_10_90':{'model.quantile_levels':[.1,.9]},
    'quantiles_25_75':{'model.quantile_levels':[.25,.75]},
}

def run():
    market=load_market(SimpleNamespace(name=BASE['name'],data=DataCfg(**BASE['data'])))
    prices=market.panel.loc[BASE['data']['start']:BASE['data']['end'],BASE['data']['tickers']]
    windows=build_n2_windows(len(prices),BASE['windows'])
    previous=None
    for name,overrides in CASES.items():
        cfg=deepcopy(BASE)
        for key,value in overrides.items():
            group,_,param=key.partition('.')
            if param:
                cfg[group][param]=value
            else:
                cfg[group]=value
        dest=ROOT/name
        dest.mkdir(parents=True,exist_ok=True)
        cfg['out_dir']=str(dest)
        (dest/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
        args=bridge.settings(cfg)
        fit_key=(args.normalized,tuple(args.levels))
        if fit_key!=previous:
            fitted,reg=bridge.fit_windows(cfg,prices,market.index.loc[prices.index],windows)
            previous=fit_key
        runs=deepcopy(fitted)
        for w in runs:
            if not w['ok']:
                continue
            cal=w['calibration']
            correction=bridge.v2.conformal_q(cal.score.to_numpy(),args.alpha_v2)
            ref=np.quantile(cal.q_high-cal.q_low+2*correction,args.ref_quantile)
            w['model']['CQR_width_bp']=ref*1e4
            for pair in w['pairs_data']:
                pair['wref']=ref
        d=bridge.evaluate(cfg,args,runs,reg)
        (dest/'n2_verification.json').write_text(json.dumps(d,indent=2))
        pd.DataFrame(d['trades']).to_csv(dest/'n2_trades.csv',index=False)
        print(name,d['portfolio']['n_trades'],d['portfolio']['cum_return_pct'],flush=True)

if __name__=='__main__':
    run()
