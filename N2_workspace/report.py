import csv
import json
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parent
paper, saved, fresh = [json.loads((root / f).read_text()) for f in
    ('reference/targets.json','saved/n2_verification.json','rerun/n2_verification.json')]
rows = []

def compare(section, label, target, old, new):
    precision = len(str(target).partition('.')[2])
    match = round(new, precision) == target
    rows.append([section, label.replace('_',' '), target, old, new,
                 round(new-target, 6), 'Match' if match else 'Different'])

for key in ('n_obs','n_windows'):
    compare('I · Sample',key,paper[key],saved[key],fresh[key])
for group, number in zip(('screening','forecast','regime','conformal','selective','portfolio'),
                         ('II','III','IV','V','VI','VIII')):
    for key, target in paper[group].items():
        a,b = saved[group][key],fresh[group][key]
        section = number+' · '+group.title()
        if isinstance(target,list):
            for i, bound in enumerate(('low','high')):
                compare(section,key+' '+bound,target[i],a[i],b[i])
        else:
            compare(section,key,target,a,b)

def table(head, data, file):
    with (root/file).open('w',newline='') as out:
        csv.writer(out).writerows([head,*data])
    def cell(x):
        return escape(f'{x:.6f}'.rstrip('0').rstrip('.') if isinstance(x,float) else str(x))
    return '<table><thead><tr>'+''.join(f'<th>{x}</th>' for x in head)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join(f'<td>{cell(x)}</td>' for x in row)+'</tr>' for row in data)+'</tbody></table>'

metrics = table(['Table','Metric','Paper','Old run','Full sample','Full − paper','Status'],rows,'comparison.csv')
keys = ['window','regime','size','exit_reason','net_bp','pair','side']
trades = table(['Source',*keys],[[name,*[t.get(k,'—') for k in keys]]
    for name,d in zip(('Paper','Old run','Full sample'),(paper,saved,fresh)) for t in d['trades']],'trades.csv')
count = sum(r[-1]=='Match' for r in rows)
print(count,len(rows),saved==fresh)
(root/'index.html').write_text(f"""<!doctype html><meta charset=utf-8><title>N2 | RAC-SPT</title>
<style>
body{{max-width:1080px;margin:4% auto;padding:0 2%;font:16px/1.55 system-ui;color:#173348;background:#f4f8fa}}
a,h2{{color:#006961}}table{{width:100%;background:white;border-collapse:collapse;font:14px system-ui;font-variant-numeric:tabular-nums}}
td,th{{padding:10px;text-align:right;border-bottom:1px solid #dae5eb}}th{{background:#153449;color:white;position:sticky;top:0}}
:is(td,th):nth-child(-n+2){{text-align:left}}tr:hover{{background:#eef7ff}}
#metrics td:last-child{{color:#963914}}#metrics .match td:last-child{{color:#00735e}}
.hide .match{{display:none}}@media print{{th{{position:static}}tr{{break-inside:avoid}}}}
</style>
<b>RAC-SPT &nbsp; / &nbsp; INDIA • 20 EQUITIES</b><h1>N2 replication report</h1>
<a href="reference/N2_IEEE-6.pdf">Paper</a> · <a href="comparison.csv">Metrics CSV</a> ·
<a href="trades.csv">Trades CSV</a> · <a href="rerun/log.txt">Run log</a> · <a href="#trades">Jump to trades</a>
<h2>{count} of {len(rows)} summary values match at paper precision</h2>
<p>Full sample • {fresh['n_obs']:,} rows from {fresh['data']['start']} to {fresh['data']['end']}.
Out of sample from {fresh['data']['oos']}. Old run uses a shorter sample and earlier implementation.
The source data and unpublished parameters were reconstructed. See the log for model convergence warnings.</p>
<p><a href="rerun/windows.csv">Windows</a> · <a href="rerun/signals.csv">Signals</a> ·
<a href="rerun/daily.csv">Daily returns</a> · <a href="rerun/n2_trades.csv">Trade ledger</a></p>
<p>Regime shares and pct values are percentages. Differences for these rows are percentage points. bp means basis points.
See <a href="README.md">Table I and sample audit</a> for the full configuration. Table VII is listed separately.</p>
<label><input type=checkbox onchange="document.getElementById('metrics').classList.toggle('hide',this.checked)"> Show differences only</label>
<div id=metrics>{metrics}</div><h2 id=trades>VII · Individual trades</h2>
<p>Grouped by source. The paper omits pair and side. Window numbers identify the trading periods.</p>{trades}
<script>for(const r of document.querySelectorAll('#metrics tbody tr')) if(r.lastChild.textContent==='Match')r.className='match'</script>""")
