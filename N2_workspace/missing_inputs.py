from PIL import Image,ImageDraw,ImageFont
import csv
sections=[
('01   Market data and pair selection',[
('Price history','20 stocks + NIFTY 50','Adjusted closes, rebuilt sample','Original CSVs and adjustment rules'),
('Missing sessions','No cleaning rules','Forward-fill benchmark gaps','Calendar and gap policy'),
('Correlation','Pearson returns','Minimum 0.30','Cutoff and signed vs. absolute'),
('Cointegration','Engle–Granger','p ≤ 0.05, AIC, intercept','Cutoff, lag rule and regression order'),
('Hedge stability','Stability filter','CV ≤ 0.30 over 4 blocks','CV formula, cutoff and block count'),
('Half-life','Half-life filter','2–60 trading days','Estimator and allowed range'),
('Pair ranking','30 initial selections','Lowest p first, up to 10 per window','Ranking, cap and stock reuse'),
('Both halves','Test each half','p ≤ 0.10 in each half','Separate significance threshold'),
('Shadow trades','≥3 trades, ≥22 bp avg.','20-day limit, net of costs','Holding limit and gross vs. net')]),
('02   Forecasting and uncertainty',[
('Feature timing','Rolling z-score','20-day lookback, 5-day forecast','Lookback and forecast horizon'),
('Training split','Chronological split','72% training, seed 42','Split, seed and randomization'),
('Random Forest','Model named','250 trees, depth 6, leaf min. 5','Tree settings and 80% feature share'),
('Gradient boosting','Quantile models','100 trees, depth 4, leaf min. 8','Tree settings and learning rate 0.08'),
('Quantile levels','60% target coverage','20th and 80th percentiles','Lower and upper quantiles'),
('Calibration','Matured scores','Last 126 scores, pooled by pair','Window, pooling and quantile rule'),
('Adaptive updates','5-day delay','Step 0.01, alpha limits 0.05–0.80','Step, limits and per-regime updates'),
('Market regimes','Bull, Bear, Sideways','Gaussian HMM, 20-day features','Classifier, features and state labels'),
('Regime fitting','No fit settings','200 iterations, sticky prior 100','Fit settings and initialization')]),
('03   Trading and portfolio accounting',[
('Entry and profit exit','Z-score rules','Entry at |z| > 2, exit level 0.5','Exact thresholds and exit rule'),
('Cost hurdle','10 bp per side','Extra 2 bp for entry only','Safety margin and unit conversion'),
('Position sizing','Inverse interval width','Floor 0.25, reference percentile 55','Floor and reference width rule'),
('Regime sizing','Bear exposure halved','Bull 1.0, Sideways 1.0','Other exposure multipliers'),
('Capital allocation','10 slots, idle cash','Size ÷ 10, spread ÷ (1 + |β|)','Leverage and net bp definition'),
('Portfolio return','Summary totals','Daily mark-to-market, compounded','Dated trades and daily P&L ledger'),
('Sharpe interval','Block bootstrap','21-day blocks, 1,000 draws','Block length, draws and seed')])]
im=Image.new('RGB',(2100,2590),'#F1F5F8'); d=ImageDraw.Draw(im)
navy='#132E45'; teal='#006A64'
def label(x,y,s,size,color=navy,bold=False,w=1950):
    while True:
        f=ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-'+('Bold' if bold else 'Regular')+'.ttf',size)
        if d.textlength(s,font=f)<w:break
        size-=1
    d.text((x,y),s,font=f,anchor='lm',fill=color)
d.rectangle((0,0,2100,279),fill=navy)
label(73,56,'N2    /    RAC-SPT      •      REPLICATION CHECKLIST',32,'#8CE2D3',True)
label(70,137,'Missing inputs for exact reproduction',76,'white',True)
label(73,226,'The paper specifies part of each row. The backtest column shows the choices made for this run.',36,'white')
heads=['Input','Paper specifies','Backtest used','Still needed from original run']
def row(y,values,head=False):
    for x,w,v,color in zip([74,458,865,1460],[361,380,565,574],values,[navy,'#465E74',teal,'#8A4019']):
        label(x,y,v,34 if head else 32,color,head or x==74,w)
row(337,heads,True)
y=390
with open('N2_missing_inputs.csv','w',newline='') as file:
    writer=csv.writer(file);writer.writerow(['Stage']+heads)
    for title,items in sections:
        d.rounded_rectangle((46,y,2054,y+70),12,fill='#D9E6F0')
        label(74,y+35,title,36,navy,True);y+=70
        for i,values in enumerate(items):
            writer.writerow([title]+list(values))
            d.rectangle((46,y,2054,y+70),fill='white' if i%2==0 else '#F8FBFC')
            row(y+35,values);y+=70
        y+=20
label(74,y+39,'First check the original price files and Engle–Granger settings. The first count difference is 127 vs. 124 pairs.',35,navy,True)
label(74,y+104,'Sources    /    N2_IEEE-6.pdf, Sections III–IV     •     configs/n2_paper.yaml     •     scripts/run_n2_paper.py',29,'#465E74')
im.save('N2_missing_inputs.png')
im.thumbnail((560,700));im.save('/tmp/n2missing.png')
