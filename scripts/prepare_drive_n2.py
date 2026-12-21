"""Split Drive data without rounding. Check dates and benchmark gaps before running."""
from pathlib import Path
import csv
import yaml
base=Path('data/drive_n2')
cfg=yaml.safe_load(Path('configs/n2_paper.yaml').read_text())
with (base/'n2_dataset.csv').open() as src:
    header,*rows=csv.reader(src)
assert header==['Date',*cfg['data']['tickers'],cfg['data']['index']]
dates=[r[0] for r in rows]
assert dates==sorted(set(dates))
assert [r[0] for r in rows if not r[-1]]==[r['Date'] for r in csv.DictReader((base/'missing_benchmark_dates.csv').open())]
assert all(all(r[1:-1]) for r in rows)
with (base/'panel.csv').open('w') as stocks,(base/'panel_index.csv').open('w') as index:
    csv.writer(stocks).writerows(r[:-1] for r in [header,*rows])
    csv.writer(index).writerows([r[0],r[-1]] for r in [header,*rows] if r[-1])
cfg['data']['cache']=str(base/'panel.csv')
cfg['out_dir']='results/N2/experiments/drive'
Path('configs/n2_drive.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
