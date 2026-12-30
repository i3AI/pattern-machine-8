from score import *
from reports.notebook import render,table
data=json.loads((BASE/'summary.json').read_text())
def pct(v):return f'{100*v:+.2f}%'
def ci(v):return f'{v[0]*100:+.2f} [{v[1]*100:+.2f}, {v[2]*100:+.2f}]'
teal='#006e6a'
red='#b84425'
ink='#122e38'
def svg(w,h,title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{title}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{ink}">'
def label(x,y,t,anchor='start',size=15):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,color,width=1):
    return f'<path d="{path}" stroke="{color}" fill="none" stroke-width="{width}"/>'
def plot(c):
    s=svg(534,277,c+' · total forecast error saved after the link returned')
    s+=label(15,31,c+' · after the link returned',size=21)
    x=lambda v:300+2600*v
    for v in (-6,-4,-2,0,2,4,6):
        s+=line(f'M{x(v/100)} 57V245','#829989' if v==0 else '#cad9d3')+label(x(v/100),262,str(v)+'%','middle',14)
    for j,(k,color) in enumerate([('Across',red),('Scalar','#879998'),('Matrix','#879998'),('Effect',teal),('Old','#5a7798')]):
        v,l,h=data[c]['late']['total']['summary'][k][:3]
        y=75+38*j
        s+=label(14,y+5,k)+line(f'M300 {y}H{x(v)}',color,19)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -6v12M{x(l)} {y-6}v12',ink,1.6)+label(526,y+5,f'{v:+.2%}','end')
    return s+'</g></svg>'

def trace():
    s=svg(960,342,'Trajectory of total savings relative to Fast')
    for j,c in enumerate(CASES):
        l=54+j*475
        s+=label(l,29,c,size=20)+label(l+170,29,'Independent')
        s+=f'<rect x="{l+170}" width="102" y="44" height="245" fill="#f8dbc8"/>'
        for v in (-30,-20,-10,0,10):
            y=110-5.6*v
            s+=line(f'M{l} {y}h408','#879c94' if not v else '#c2d4ca')+label(l-4,y+5,str(v)+'%','end',13)
        for k in [0,80,160,256,304,384]:s+=label(l+17*k/16,310,str(k),'middle')
        for k,color in [(1,red),(8,'#968452'),(4,teal),(10,'#5a7798')]:
            points=' '.join(f'{l+8.5+t*17},{110-560*v:.2f}' for t,v in enumerate(data[c]['totalCurve'][k]) if k!=10 or t>=10)
            dash='5 3' if k==10 else 'none'
            s+=f'<polyline points="{points}" stroke-width="2.6" fill="none" stroke="{color}" stroke-dasharray="{dash}"/>'
    return s+'</g></svg>'

def contrast(c):
    return table(['Period','Difference','Points [95% interval]','Positive','Median','Worst','Seed'],
        [[period,key,ci(v),f'{v[3]}/20',f'{100*v[4]:+.2f}',f'{100*v[5]:+.2f}',v[6]]
         for period in ('linked','late') for key,v in data[c][period]['total']['diff'].items()])
def periods(c):
    return table(['Period','Metric',*METHODS],
        [[p,k,*[pct(v[0]) for v in data[c][p][k]['summary'].values()],*(['—'] if b<160 else [])]
         for p,(b,e) in PHASES.items() for k in ('total','centered','offset','first','rest')])
primary=table(['Receiver','Period','Effect vs Fast','Effect − Across','Effect − Matrix','Effect − Broken'],
    [[c,p,*[ci(data[c][p]['total']['diff']['Effect-'+k]) for k in ('Fast','Across','Matrix','Broken')]]
     for c in CASES for p in ['linked','late']])
timing=table(['Receiver','Period','Effect','Old','Old − Effect [95% interval]','Home','Joint'],
    [[c,p,*[pct(d['summary'][k][0]) for k in ['Effect','Old']],ci(d['diff']['Old-Effect']),
      *[pct(d['summary'][k][0]) for k in ['Home','Joint']]]
     for c in CASES for p in ['break','independent','return','late','sinceCopy'] for d in [data[c][p]['total']]])
trade=table(['Receiver','Period','Method','Total','Centered','Offset contribution','First 8','Last 49'],
    [[c,p,m,*[pct(data[c][p][k]['summary'][m][0]) for k in ['total','centered','offset','first','rest']]]
     for c in CASES for p in ['linked','late'] for m in ['Across','Effect']])
render(BASE,plot('Springs'),dict(names=METHODS,records=json.loads((BASE/'examples.json').read_text())),other=plot('Traffic'),trace=trace(),
       primary=primary,timing=timing,trade=trade,sc=contrast('Springs'),tc=contrast('Traffic'),sp=periods('Springs'),tp=periods('Traffic'))
