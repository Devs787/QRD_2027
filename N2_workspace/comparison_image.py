from PIL import Image,ImageDraw,ImageFont
import csv
from pathlib import Path
root=Path(__file__).parent
rows=list(csv.DictReader((root/'comparison.csv').open()))
im=Image.new('RGB',(1600,2270),'#F3F6FA')
d=ImageDraw.Draw(im)
navy='#122D45'; teal='#006E65'; blue='#305AAB'
def label(x,y,s,n=34,c=navy,b=False,right=False):
    f=ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-'+('Bold' if b else 'Regular')+'.ttf',n)
    d.text((x,y),s,fill=c,font=f,anchor='rm' if right else 'lm')
d.rectangle((0,0,1600,283),fill=navy)
label(75,56,'N2    /    RAC-SPT                                         INDIA     •     20 EQUITIES     •     NIFTY 50',29,'#8CE2D3',True)
label(72,139,'Paper vs. full-period backtest',76,'white',True)
label(76,228,'1 Jan 2014 – 15 Dec 2026     /     3,195 observations     /     22 walk-forward windows',33,'#D0DFEC')
for x,title,color in zip([77,929,1232,1518],['Metric','Paper','Backtest','Difference'],[navy,blue,teal,navy]):
    label(x,352,title,35,color,True,x>77)
y=401
for title,items in [
('01     Pair screening',[(2,'Pairs tested'),(3,'Passed correlation filter'),(4,'Passed cointegration test'),(8,'Initially selected pairs'),(11,'Final selected pairs')]),
('02     Forecasts and prediction intervals',[(12,'Mean absolute error',1,' bp'),(14,'Directional accuracy',2,'%'),(19,'Observed coverage',2,'%'),(20,'Mean interval width',1,' bp')]),
('03     Trade execution',[(25,'Candidate signals'),(26,'Trades executed'),(29,'Abstention rate',2,'%'),(38,'Win rate',1,'%')]),
('04     Portfolio performance',[(32,'Cumulative return',3,'%'),(35,'Sharpe ratio',3),(36,'Maximum drawdown',3,'%'),(34,'Annualized volatility',3,'%'),(39,'Transaction costs',3,'%')])]:
    d.rounded_rectangle((55,y,1545,y+64),12,fill='#DCE7F1')
    label(78,y+32,title,33,navy,True)
    y+=64
    for i,name,*fmt in items:
        r=rows[i]
        n,u=(fmt+[0,''])[0] if fmt else 0,fmt[1] if len(fmt)>1 else ''
        d.rectangle((55,y,1545,y+75),fill='white')
        label(78,y+37,name,34)
        for x,k,c in [(929,'Paper',blue),(1232,'Full sample',teal),(1518,'Full − paper',navy)]:
            v=float(r[k]); diff=x==1518
            val=('+' if diff and v>0 else '')+f'{v:,.{n}f}'+(' pp' if diff and u=='%' else u)
            label(x,y+37,val.replace('-','−'),34,c,not diff,True)
        y+=75
        d.line((75,y-1,1520,y-1),fill='#D9E2EB',width=2)
    y+=14
label(75,y+32,'Difference = backtest minus paper.     pp = percentage points.     bp = basis points.',29,navy,True)
label(75,y+85,'The backtest uses reconstructed prices and assumptions for settings omitted from the paper.',29)
label(75,y+132,'Sources   /   N2_IEEE-6.pdf, Tables II–VIII   •   Full-sample backtest, comparison.csv',26,'#526B80')
im.save(root/'N2_comparison.png')
im.thumbnail((440,630));im.save('/tmp/n2preview.png')
