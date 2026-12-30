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
    s=svg(534,312,c+' · first sixteen blocks back')
    s+=label(15,31,c+' · first sixteen blocks back',size=21)
    x=lambda v:253+3000*v
    for v in [-4,-2,0,2,4,6]:
        s+=line(f'M{x(v/100)} 53V278','#829989' if v==0 else '#cad9d3')+label(x(v/100),297,str(v)+'%','middle',14)
    for j,k in enumerate(['Live','ProbeLive','Support','ProbeSupport','Frozen','ProbeFrozen']):
        v,l,h=data['Return'][c]['back']['total']['summary'][k][:3]
        y=69+38*j
        color='#557790' if k.startswith('Probe') else (teal if v>0 else red)
        s+=label(12,y+5,k)+line(f'M253 {y}H{x(v)}',color,18)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -6v12M{x(l)} {y-6}v12',ink,1.6)+label(524,y+5,f'{v:+.2%}','end')
    return s+'</g></svg>'

def trace():
    s=svg(960,327,'Use of the old response by all 24 sensors on the return path')
    for j,c in enumerate(CASES):
        l=54+j*475
        s+=label(l,29,c,size=20)+label(l+170,29,'Absent')
        s+=f'<rect x="{l+170}" width="102" y="44" height="231" fill="#f8dbc8"/>'
        for v in [0,25,50,75,100]:
            y=275-2.3*v
            s+=line(f'M{l} {y}h408','#879c94' if not v else '#c2d4ca')+label(l-4,y+5,str(v)+'%','end',13)
        for k in [0,80,160,256,320,384]:s+=label(l+17*k/16,301,str(k),'middle')
        for k,color in [(0,red),(1,teal),(2,'#557790')]:
            values=np.array(data['Return'][c]['use'][k]).reshape(-1,8).mean(1)
            points=' '.join(f'{l+4.25+t*8.5},{275-230*v:.2f}' for t,v in enumerate(values))
            dash='5 3' if k==2 else 'none'
            s+=f'<polyline points="{points}" stroke-width="2.6" fill="none" stroke="{color}" stroke-dasharray="{dash}"/>'
    return s+'</g></svg>'

def contrast(path):
    p='back' if path=='Return' else 'late'
    return table(['Receiver','Difference','Points [95% interval]','Positive','Median','Worst','Seed'],
        [[c,key,ci(v),f'{v[3]}/20',f'{100*v[4]:+.2f}',f'{100*v[5]:+.2f}',v[6]]
         for c in CASES for key,v in data[path][c][p]['total']['diff'].items()])
def periods(c):
    return table(['Path','Period','Metric',*METHODS],
        [[path,p,k,*[pct(v[0]) for v in data[path][c][p][k]['summary'].values()],*(['—']*3 if b<256 else [])]
         for path in PATHS for p,(b,e) in PHASES.items() for k in ('total','centered','offset','first','rest')])
primary=table(['Receiver','Method','In service','With old choice','Probe minus service','Service vs Private'],
    [[c,m,ci(d['summary'][m]),ci(d['summary']['Probe'+m]),ci(d['diff']['Probe'+m+'-'+m]),ci(d['diff'][m+'-Private'])]
     for c in CASES for m in BANK for d in [data['Return'][c]['back']['total']]])
timing=table(['Receiver','Path','Period','Live','Support','Frozen','Private','Pool','Random'],
    [[c,path if p not in ['start','practiced','onset','gap'] else 'Both',p,*[pct(data[path][c][p]['total']['summary'][k][0]) for k in [*BANK,'Private','Pool','Random']]]
     for c in CASES for path in PATHS for p in PHASES if path=='Return' or p not in ['start','practiced','onset','gap']])
adapt=table(['Receiver','Method','Saved [95% interval]','Over Frozen','Over Private'],
    [[c,m,ci(d['summary'][m]),ci(d['diff'][m+'-Frozen']),ci(d['diff'][m+'-Private'])]
     for c in CASES for m in BANK[:2] for d in [data['Delay'][c]['late']['total']]])
render(BASE,plot('Traffic'),dict(names=METHODS,records=json.loads((BASE/'examples.json').read_text())),other=plot('Springs'),trace=trace(),
       primary=primary,timing=timing,adapt=adapt,sc=contrast('Return'),tc=contrast('Delay'),sp=periods('Springs'),tp=periods('Traffic'))
