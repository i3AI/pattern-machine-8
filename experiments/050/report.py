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
    s=svg(534,309,c+' · lifetime savings relative to Fast')
    s+=label(15,31,c+' · lifetime error saved',size=21)
    x=lambda v:192+4500*v
    for v in [-1,0,1,2,3,4,5]:
        s+=line(f'M{x(v/100)} 53V278','#829989' if v==0 else '#cad9d3')+label(x(v/100),297,str(v)+'%','middle',14)
    for j,k in enumerate(['Private','Pool','Random','Learned','Pair12','Told']):
        v,l,h=data[c]['life']['total']['summary'][k][:3]
        y=69+38*j
        color=teal if k=='Learned' else ('#5a7798' if k in ['Pair12','Told'] else red if v<0 else '#889c95')
        s+=label(14,y+5,k)+line(f'M192 {y}H{x(v)}',color,19)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -6v12M{x(l)} {y-6}v12',ink,1.6)+label(520,y+5,f'{v:+.2%}','end')
    return s+'</g></svg>'

def trace():
    s=svg(960,342,'Trajectory of total savings relative to Fast')
    for j,c in enumerate(CASES):
        l=54+j*475
        s+=label(l,29,c,size=20)+label(l+170,29,'Reversed')
        s+=f'<rect x="{l+170}" width="102" y="44" height="245" fill="#f8dbc8"/>'
        for v in [-20,-15,-10,-5,0,5]:
            y=108-8*v
            s+=line(f'M{l} {y}h408','#879c94' if not v else '#c2d4ca')+label(l-4,y+5,str(v)+'%','end',13)
        s+=line(f'M{l+102} 44V289','#7998a3')
        for k in [0,96,160,256,320,384]:s+=label(l+17*k/16,310,str(k),'middle')
        for k,color in [(1,red),(11,'#5a7798'),(9,teal)]:
            points=' '.join(f'{l+8.5+t*17},{108-800*v:.2f}' for t,v in enumerate(data[c]['curve'][k]))
            dash='5 3' if k==11 else 'none'
            s+=f'<polyline points="{points}" stroke-width="2.6" fill="none" stroke="{color}" stroke-dasharray="{dash}"/>'
    return s+'</g></svg>'

def contrast(c):
    return table(['Period','Difference','Points [95% interval]','Positive','Median','Worst','Seed'],
        [[period,key,ci(v),f'{v[3]}/20',f'{100*v[4]:+.2f}',f'{100*v[5]:+.2f}',v[6]]
         for period in ('life','entry') for key,v in data[c][period]['total']['diff'].items()])
def periods(c):
    return table(['Period','Metric',*METHODS],
        [[p,k,*[pct(v[0]) for v in data[c][p][k]['summary'].values()]]
         for p in PHASES for k in ('total','centered','offset','first','rest')])
primary=table(['Receiver','Period','Learned vs Fast','Over Private','Over Pool','Over Random'],
    [[c,p,*[ci(data[c][p]['total']['diff']['Learned-'+k]) for k in ('Fast','Private','Pool','Random')]]
     for c in CASES for p in ['life','entry']])
timing=table(['Receiver','Period','Private','Learned','Fixed','Told','Learned centered'],
    [[c,p,*[pct(data[c][p]['total']['summary'][k][0]) for k in ['Private','Learned','Fixed','Told']],
      pct(data[c][p]['centered']['summary']['Learned'][0])]
     for c in CASES for p in ['start','entry','change','changed','back','late','C','D','life']])
scale=table(['Receiver','Pair1','Pair4','Pair12','12 − 1 [95% interval]','Pair12 − Learned'],
    [[c,*[pct(d['summary'][k][0]) for k in ['Pair1','Pair4','Pair12']],ci(d['diff']['Pair12-Pair1']),
      ci(d['diff']['Pair12-Learned'])] for c in CASES for d in [data[c]['life']['total']]])
render(BASE,plot('Traffic'),dict(names=METHODS,records=json.loads((BASE/'examples.json').read_text())),other=plot('Springs'),trace=trace(),
       primary=primary,timing=timing,scale=scale,sc=contrast('Springs'),tc=contrast('Traffic'),sp=periods('Springs'),tp=periods('Traffic'))
