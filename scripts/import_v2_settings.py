"""Read the supplied script's literal defaults without running it."""
import ast
from pathlib import Path
import yaml
src=Path('results/RAC-SPT/main/run.py')
tree=ast.parse(src.read_text())
const={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body
       if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
       and n.targets[0].id in ('SEED','STOCKS','INDEX_TICKER')}
defaults={}
for node in ast.walk(tree):
    if isinstance(node,ast.Call) and getattr(node.func,'attr','')=='add_argument':
        for kw in node.keywords:
            if kw.arg=='default':
                defaults[node.args[0].value[2:].replace('-','_')]=ast.literal_eval(kw.value)
d=defaults
cfg=yaml.safe_load(Path('configs/n2_equations_initial.yaml').read_text())
cfg.update(seed=const['SEED'],calibration_mode='v2_shared',out_dir='results/N2/experiments/paper_v2',
           include_initial_forecasts=True,bootstrap_reps=d['boot'])
cfg['data'].update(index=const['INDEX_TICKER'],tickers=[s+'.NS' for s in const['STOCKS']])
cfg['windows'].update(step_days=d['test'])
cfg['pairs'].update(K=d['max_pairs'],min_corr=d['min_corr'],pvalue_max=d['coint_p'],
    half_life_range=[d['hl_min'],d['hl_max']],beta_cv_max=d['beta_cv'],two_half_pvalue_max=d['half_p'])
cfg['model'].update(n_estimators=d['trees'],gbr_n_estimators=d['gb_trees'])
cfg['features'].update(z_window=d['zwin'],horizon=d['h'],volatility_on_gross=True)
cfg['conformal'].update(gamma=d['gamma'])
cfg['trade'].update(z_entry=d['entry'],z_exit=d['exit_z'],safety_margin=d['margin_bps']/1e4,w_min=d['min_size'])
assert cfg['trade']['max_hold']==cfg['features']['horizon']==cfg['conformal']['update_delay']
assert d['alpha_v2']==cfg['conformal']['alpha'] and d['delay']==0
assert d['cost_bps']==cfg['trade']['c_leg']*1e4
assert cfg['pairs']['shadow_min_avg_bp']==d['cost_mult']*(2*d['cost_bps']+d['margin_bps'])
assert cfg['windows']['formation_days']==d['form'] and cfg['windows']['trading_days']==d['test']
Path('configs/n2_paper_v2.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
