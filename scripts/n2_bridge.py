"""Optional pooled workflow for run_n2_paper. No paper metrics are used here."""
from pathlib import Path
from types import SimpleNamespace
from collections import deque
import numpy as np
import pandas as pd
import n2_components as v2

def settings(cfg):
    p,f,m,c,t = [cfg[k] for k in ('pairs','features','model','conformal','trade')]
    if not (c['update_delay']==f['horizon']==t['max_hold'] and p['K']==t['max_slots']):
        raise ValueError('Shared v2 horizon and slot settings required')
    levels=m.get('quantile_levels',[c['alpha']/2,1-c['alpha']/2])
    if len(levels)!=2 or not 0<levels[0]<levels[1]<1:
        raise ValueError('Expected two ordered quantile levels between zero and one')
    if f.get('v2_predictors') and not f.get('normalize_target'):
        raise ValueError('V2 predictors require the normalized target in this comparison')
    return SimpleNamespace(v2_predictors=f.get('v2_predictors',False),levels=levels,normalized=f.get('normalize_target',False),export_v2=cfg.get('export_v2',False),
        min_group=c.get('n_min_regime'),volatility_on_gross=f.get('volatility_on_gross',False),
        include_initial=cfg.get('include_initial_forecasts',False),
        paper=cfg.get('paper_equations',False),vol_window=f.get('vol_window',20),
        epsilon=t.get('epsilon',1e-9),seed=cfg['seed'],min_corr=p['min_corr'],maxlag=p['coint_maxlag'],
        coint_p=p['pvalue_max'],beta_cv=p['beta_cv_max'],hl_min=p['half_life_range'][0],
        hl_max=p['half_life_range'][1],half_p=p['two_half_pvalue_max'],max_pairs=p['K'],
        h=f['horizon'],zwin=f['z_window'],train_frac=m['train_frac'],trees=m['n_estimators'],
        gb_trees=m['gbr_n_estimators'],gamma=c['gamma'],alpha_v2=c['alpha'],pool=c['cal_window'],
        amin=c['alpha_min'],amax=c['alpha_max'],alpha=cfg.get('v1_alpha'),alpha_bear=cfg.get('v1_alpha_bear'),
        entry=t['z_entry'],exit_z=t['z_exit'],stop=t['z_stop'],cost_bps=t['c_leg']*1e4,
        margin_bps=t['safety_margin']*1e4,min_size=t['w_min'],delay=0,model=m,blocks=p['beta_blocks'],
        min_periods=f['z_min_periods'],min_trades=p['shadow_min_trades'],shadow_bp=p['shadow_min_avg_bp'],
        bear_size=cfg['regime']['risk_multiplier']['bear'],ref_quantile=t['w_ref_quantile'])

def fit_windows(cfg, prices, index, windows):
    args=settings(cfg)
    lp=np.log(prices.rename(columns=lambda s:s.removesuffix('.NS')))
    reg=v2.compute_regime(index)
    li=np.log(index)
    market=pd.DataFrame(dict(ix_ret5=li.diff(5),ix_ret20=li.diff(20),
        ix_vol20=li.diff().rolling(20).std(),regime_score=reg.map(v2.REGIME_SCORE)))
    runs=[]
    for w in windows:
        record=dict(id=w.idx,f0=w.form_start,f1=w.form_end,t0=w.trade_start,t1=w.trade_end,
                    d_t0=prices.index[w.trade_start].date())
        runs.append(v2.run_window(record,lp,market,reg,args))
    return runs,reg


def run_pooled(cfg, prices, index, windows):
    args=settings(cfg)
    runs,reg=fit_windows(cfg,prices,index,windows)
    if args.paper:
        if cfg['calibration_mode'] not in ('separate','v2_shared','regime_pool'):
            raise ValueError('Unsupported equation calibration mode')
        return evaluate(cfg,args,runs,reg)
    if args.export_v2:
        if cfg['calibration_mode'] != 'global':
            raise ValueError('Shared v2 trace requires global calibration')
        return evaluate(cfg,args,runs,reg)
    # Report each method on identical frozen forecasts. No results select the primary mode.
    import json
    primary=cfg['calibration_mode']
    if primary not in ('global','separate','bear_ratio'):
        raise ValueError(primary)
    for mode in ('global','separate','bear_ratio'):
        dest=Path(cfg['out_dir']) if mode==primary else Path(cfg['out_dir'])/mode
        result=evaluate(dict(cfg,calibration_mode=mode,out_dir=dest),args,runs,reg)
        if mode==primary:
            main_result=result
        (dest/'n2_verification.json').write_text(json.dumps(result,indent=2))
        pd.DataFrame(result['trades']).to_csv(dest/'n2_trades.csv',index=False)
    return main_result

def calibrate(pr, args, mode):
    """Update only when the h-day outcome is observable. Keep scores pooled per pair."""
    if mode == 'regime_pool':
        return regime_pool(pr,args)
    if mode == 'global':
        return pr['global_q'].copy()
    separate = mode == 'separate'
    if mode not in ('separate','bear_ratio','v2_shared'):
        raise ValueError(mode)
    regimes=pr['regime']
    target=np.full(len(regimes),args.alpha_v2)
    if mode == 'bear_ratio':
        # Sensitivity scenario only. Transfer the v1 relative Bear discount to v2.
        target[regimes=='Bear'] *= args.alpha_bear / args.alpha
    alpha=dict.fromkeys(regimes,args.alpha_v2) if separate else {'all':target[0]}
    scores=deque(pr['scores'],maxlen=args.pool)
    q=np.zeros(len(regimes))
    lo,hi,y=pr['lo'],pr['hi'],pr['y']
    pr["adaptive_alpha"]=np.empty(len(q))
    for i,reg in enumerate(regimes):
        k=i-args.h
        if k>=0:
            key=regimes[k] if separate else 'all'
            score=max(lo[k]-y[k],y[k]-hi[k])
            miss=float(score>q[k])
            alpha[key]+=args.gamma*(target[k]-miss)
            if separate or mode == 'v2_shared':
                alpha[key]=np.clip(alpha[key],args.amin,args.amax)
            scores.append(score)
        level=alpha[reg if separate else 'all']
        pr["adaptive_alpha"][i]=level
        q[i]=np.quantile(np.fromiter(scores,float),1-np.clip(level,args.amin,args.amax))
    return q

def evaluate(cfg,args,runs,reg):
    out=Path(cfg['out_dir'])
    out.mkdir(exist_ok=True,parents=True)
    ok=[w for w in runs if w['ok']]
    funnel=pd.DataFrame([w['funnel'] for w in runs])
    funnel.to_csv(out/'windows.csv',index_label='window')
    models=pd.DataFrame([dict(window=w['id'],**w['model']) for w in ok])
    models.to_csv(out/'models.csv',index=False)
    if args.paper or args.export_v2:
        pd.concat([w['pairs'].assign(window=w['id']) for w in ok]).to_csv(out/'pairs.csv',index=False)
        pd.concat([w['calibration'] for w in ok]).to_csv(out/'calibration.csv',index=False)
    parts=[]
    trace=[]
    for w in ok:
        for pr in w['pairs_data']:
            if not args.paper:
                pr.setdefault('global_q',pr['qc'].copy())
            q=calibrate(pr,args,cfg['calibration_mode'])
            pr['qc']=q
            lo,hi=pr['lo']-q,pr['hi']+q
            y=pr['y']
            if args.export_v2:
                trace.append(pd.DataFrame(dict(
                    window=w['id'], pair=pr['name'], date=pr['dates'], in_v2=pr['in_v2'],
                    regime=pr['regime'], outcome=y, forecast=pr['yhat'], q_low=pr['lo'],
                    q_high=pr['hi'], alpha=pr['alpha_t'],
                    alpha_used=np.clip(pr['alpha_t'],args.amin,args.amax), correction=q,
                    lower=lo, upper=hi, width=hi-lo, reference_width=pr['wref'],
                    z=pr['frame'].z.values)))
            extra={}
            if args.paper:
                extra=dict(q_low=pr['lo'],q_high=pr['hi'],correction=q,alpha=pr['adaptive_alpha'],
                           reference_width=pr['wref'],z=pr['frame']['z'].values,forecast=pr['yhat'])
            if cfg['calibration_mode']=='regime_pool':
                extra.update(pool=pr['pool_used'], n_scores=pr['n_scores'])
            parts.append(pd.DataFrame(dict(**extra,window=w['id'],date=pr['dates'],pair=pr['name'],
                selected=pr['in_v2'],regime=pr['regime'],lower=lo,upper=hi,y=y,
                covered=(lo<=y)&(y<=hi),width=hi-lo)).dropna(subset=['y']))
    conf=pd.concat(parts)
    conf.to_csv(out/'intervals.csv',index=False)
    port,trades,signals=v2.simulate('N2',runs,len(reg),args)
    signals.to_csv(out/'signals.csv',index=False)
    if args.export_v2:
        history=pd.concat(trace,ignore_index=True)
        history.to_csv(out/'forecast_history.csv',index=False)
        decisions=signals.merge(history,on=['window','pair','date','regime'],
                                validate='one_to_one',suffixes=('','_forecast'))
        assert len(decisions)==len(signals)
        decisions['threshold_bp']=2*args.cost_bps+args.margin_bps
        decisions['margin_bp']=decisions.lower_bound_bp-decisions.threshold_bp
        decisions.to_csv(out/'decision_trace.csv',index=False)
    start=runs[0]['t0']
    daily=pd.Series(port[start:],index=reg.index[start:],name='return')
    daily.to_csv(out/'daily.csv')
    stats=v2.perf(port,trades,start,len(reg),args.max_pairs)
    if args.paper:
        reg.to_csv(out/"regimes.csv",header=["regime"])
    ci=v2.boot_ci(port[start:],cfg.get('bootstrap_reps',1000),cfg['bootstrap_block'],args.seed)
    ledger=[]
    for t in trades:
        ledger.append(dict(window=t['window'],pair=t['pair'],entry=str(reg.index[t['entry_idx']].date()),
            exit=str(reg.index[t['exit_idx']].date()),regime=t['regime'],size=t['size'],
            exit_reason=t['reason'],net_bp=t['net']*1e4,cost_bp=t['cost']*1e4))
    np.testing.assert_allclose(daily.sum(),sum(t['net'] for t in trades)/args.max_pairs,atol=1e-12)
    counts=['tested','corr_passed','coint_passed','pos_beta','stability_passed','halflife_passed',
            'initial_selected','two_half_coint','shadow_passed','n2_selected']
    keys=['cum_return_pct','cagr_pct','ann_vol_pct','sharpe','max_dd_pct','n_trades',
          'win_rate_pct','tx_costs_pct','gross_return_pct']
    cols=['CumRet%','CAGR%','Vol%','Sharpe','MaxDD%','Trades','WinRate%','Costs%','BeforeCosts%']
    portfolio={k:stats[col] for k,col in zip(keys,cols)}
    portfolio['sharpe_ci']=list(ci)
    rate=100*len(trades)/len(signals) if len(signals) else 0
    return dict(calibration_mode=cfg['calibration_mode'],n_windows=len(runs),n_obs=len(reg),screening=dict(zip(counts,funnel.sum().tolist())),
        forecast=dict(mae_bp=models.MAE_bp.mean(),cal_r2=models.R2_cal.mean(),dir_acc_pct=100*models.DirAcc.mean()),
        regime=reg.value_counts(normalize=True).mul(100).to_dict(),
        conformal=dict(target_pct=100*(1-args.alpha_v2),picp_pct=100*conf.covered.mean(),
            mpiw_bp=1e4*conf.width.mean(),max_shortfall_pp=max(0.,100*(1-args.alpha_v2-conf.groupby('window').covered.mean().min())),
            **{k+'_pct':100*v for k,v in conf.groupby('regime').covered.mean().items()}),
        selective=dict(candidates=len(signals),executed=len(trades),abstained=len(signals)-len(trades),
            exec_rate_pct=rate,abstain_rate_pct=100-rate,best_lb_bp=signals.lower_bound_bp.max(),
            median_lb_bp=signals.lower_bound_bp.median()),trades=ledger,portfolio=portfolio)

def regime_pool(pr, args):
    """Use legacy per-regime pools and fallback with signed Eq. 10 CQR scores."""
    from racspt.conformal import finite_sample_conformal_quantile
    from collections import defaultdict
    pools=defaultdict(lambda: deque(maxlen=args.pool))
    alpha=defaultdict(lambda: args.alpha_v2)
    def add(group, score):
        pools[group].append(score)
        pools['all'].append(score)
    for regime, score in zip(pr['calibration_regimes'],pr['scores']):
        add(regime,score)
    n=len(pr['regime'])
    q=np.empty(n)
    pr['adaptive_alpha']=np.empty(n)
    pr['pool_used'],pr['n_scores']=[],[]
    for i,regime in enumerate(pr['regime']):
        k=i-args.h
        if k>=0:
            origin=pr['regime'][k]
            y=pr['y'][k]
            score=max(pr['lo'][k]-y,y-pr['hi'][k])
            add(origin,score)
            miss=float(score>q[k])
            alpha[origin]=np.clip(alpha[origin]+args.gamma*(args.alpha_v2-miss),args.amin,args.amax)
        group=regime if len(pools[regime])>=args.min_group else 'all'
        pr['adaptive_alpha'][i]=alpha[group]
        pr['pool_used'].append(group)
        pr['n_scores'].append(len(pools[group]))
        q[i]=finite_sample_conformal_quantile(list(pools[group]),alpha[group])
    return q
