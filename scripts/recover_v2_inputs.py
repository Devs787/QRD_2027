"""Export intermediate arrays from the shared script, without changing its file or predictions."""
from pathlib import Path
import hashlib
import sys
import json
import platform
from importlib.metadata import version
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parents[1]
source=root/'results/RAC-SPT/run.py'
out=root/'results/RAC-SPT/model_records'
out.mkdir(exist_ok=True)
calibration=[]
forecasts=[]
windows=[]
def capture(w,frames,ca,yca,pred_ca,lo_c,hi_c,E,qc0,wref,pdata,args):
    # Match the order of pd.concat in run_window, including duplicated dates.
    labels=[]
    for key,frame in frames.items():
        portion=frame.iloc[w['f0']:w['f1']-args.h][ns['FEATURES']+['y','pos']].dropna()
        labels.extend(['/'.join(key)]*len(portion))
    cut=w['f0']+int(.75*(w['f1']-args.h-w['f0']))
    order=pd.concat([fr.iloc[w['f0']:w['f1']-args.h][ns['FEATURES']+['y','pos']].dropna()
                     for fr in frames.values()])
    order['pair']=labels
    ordered=order[order.pos>cut]
    assert ordered.index.equals(ca.index)
    np.testing.assert_allclose(ordered.y,yca)
    calibration.append(pd.DataFrame(dict(window=w['id'],pair=ordered.pair.values,date=ca.index,
        outcome=yca,forecast=pred_ca,q_low=lo_c,q_high=hi_c,score=E,static_correction=qc0,
        static_width=hi_c-lo_c+2*qc0,reference_width=wref)))
    windows.append(dict(window=w['id'],start=w['d_t0'],**w['model'],static_correction=qc0,reference_width=wref))
    for p in pdata:
        lo,hi=p['lo']-p['qc'],p['hi']+p['qc']
        forecasts.append(pd.DataFrame(dict(window=w['id'],pair=p['name'],date=p['dates'],in_v2=p['in_v2'],
            regime=p['regime'],outcome=p['y'],forecast=p['yhat'],q_low=p['lo'],q_high=p['hi'],
            alpha=p['alpha_t'],alpha_used=np.clip(p['alpha_t'],.02,.90),correction=p['qc'],
            lower=lo,upper=hi,width=np.maximum(0.0,hi-lo),reference_width=p['wref'],z=p['frame'].z.values)))
    (out/'settings.json').write_text(json.dumps({**vars(args),'out':'temporary','cache':'Drive CSV',
        'seed':ns['SEED'],'features':ns['FEATURES'],'python':platform.python_version(),
        'versions':{pkg:version(pkg) for pkg in ('pandas','numpy','scikit-learn','scipy','statsmodels')},
        'script_sha256':hashlib.sha256(source.read_bytes()).hexdigest()},indent=2))
def local_data(args):
    prices=pd.read_csv(root/'data/drive_n2/n2_dataset.csv',index_col=0,parse_dates=True)
    idx=prices.pop(ns['INDEX_TICKER'])
    prices.columns=prices.columns.str.removesuffix('.NS')
    prices=prices[list(ns['STOCKS'])]
    prices=prices.loc[:,prices.notna().mean()>=.98].ffill(limit=3).dropna()
    return prices,idx.reindex(prices.index).ffill()

marker='    w["pairs_data"], w["conf"], w["ok"] = pdata, pd.concat(recs), True'
src=source.read_text()
assert src.count(marker)==1
ns=dict(__name__='v2_export',__file__=str(source),capture=capture)
exec(compile(src.replace(marker,marker+'\n    capture(w,frames,ca,yca,pred_ca,lo_c,hi_c,E,qc0,wref,pdata,args)'),str(source),'exec'),ns)
ns['load_data']=local_data
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    sys.argv=[str(source),'--out',tmp]
    ns['main']()
    for name in ['step6_candidates_v2.csv','step7_trades_N2.csv','step9_performance.csv']:
        (out/name).write_bytes((Path(tmp)/name).read_bytes())
pd.concat(calibration).to_csv(out/'calibration.csv',index=False)
pd.concat(forecasts).to_csv(out/'forecast_history.csv',index=False)
pd.DataFrame(windows).to_csv(out/'reference_widths.csv',index=False)
