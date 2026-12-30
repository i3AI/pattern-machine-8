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
    s=svg(534,284,c+' · lifetime reduction in target error')
    s+=label(15,31,c+' · lower cost than random',size=20)
    x=lambda v:114+870*v
    for v in [0,10,20,30,40]:
        s+=line(f'M{x(v/100)} 50V246','#829989' if v==0 else '#cad9d3')+label(x(v/100),268,str(v)+'%','middle',14)
    for j,k in enumerate(['Idle','Fixed','Immediate','Slow','Direct']):
        v,l,h=data[c]['life']['skill'][k][:3]
        y=69+39*j
        color={'Slow':teal,'Immediate':red,'Direct':'#557790'}.get(k,'#8da19a')
        s+=label(10,y+5,k)+line(f'M{x(0)} {y}H{x(v)}',color,18)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -6v12M{x(l)} {y-6}v12',ink,1.6)+label(523,y+5,f'{v:+.2%}','end')
    return s+'</g></svg>'


def trace():
    s=svg(960,320,'Cost saved vs Random over time')
    for j,c in enumerate(CASES):
        l=54+j*475
        s+=label(l,29,c,size=20)+label(l+155,29,'Other control')
        s+=f'<rect x="{l+136}" width="136" y="44" height="224" fill="#f8dbc8"/>'
        for v in [0,10,20,30,40]:
            y=256-5*v
            s+=line(f'M{l} {y}h408','#879c94' if not v else '#c2d4ca')+label(l-4,y+5,str(v)+'%','end',13)
        for k in [0,1024,2048,3072]:s+=label(l+408*k/D,293,str(k),'middle')
        for k,color in [(1,red),(4,'#557790'),(0,teal)]:
            points=' '.join(f'{l+(t+.5)*8.5},{256-500*v:.2f}' for t,v in enumerate(data[c]['curve'][k]))
            s+=f'<polyline points="{points}" stroke-width="2.6" fill="none" stroke="{color}" stroke-dasharray="{"5 3" if k==4 else "none"}"/>'
    return s+'</g></svg>'


def interval(d):return f'{d[0]:.4f} [{d[1]:.4f}, {d[2]:.4f}]'
def val(v):return f'{v[0]:.1%}'
contrast=table(['World','Slow minus','Points [95% interval]','Positive','Median','Worst','Seed'],
    [[c,key,ci(v),f'{v[3]}/20',f'{100*v[4]:+.2f}',f'{100*v[5]:+.2f}',v[6]]
     for c,d in data.items() for key,v in d['life']['diff'].items()])
periods=table(['World','Period',*METHODS],[[c,p,*[pct(v[0]) for v in d[p]['skill'].values()]] for c,d in data.items() for p in PHASES])
access=table(['World','Controller','In contact','Used','Best or tied','Excess cost','Actual cost'],
    [[c,m,val(d['contact'][m]) if m in d['contact'] else '—',val(d['use'][m]),val(d['best'][m]),f"{d['gap'][m][0]:.4f}",f"{d['loss'][m][0]:.4f}"] for c in CASES for d in [data[c]['life']] for m in METHODS])
effects=table(['World','Forecast','Effect error','Zero prediction','Error saved [95% interval]'],
    [[c,m,f"{d['effect'][m][0]:.4f}",f"{d['null'][m][0]:.4f}",interval(d['gain'][m])] for c in CASES for d in [data[c]['life']] for m in METHODS[:5]])
feedback=table(['World','Target','Alone vs Fast','Corrected vs Fast [95% interval]','Positive'],
    [[c,k,pct(r['Alone'][0]),ci(r['Corrected']),str(r['Corrected'][3])+'/20'] for c in CASES for k in ['internal','external'] for r in [data[c]['life'][k]]])
timing=table(['World','Period','Slow access','Slow use','Slow','Immediate','Direct'],
    [[c,k,val(d['contact']['Slow']),val(d['use']['Slow']),*[pct(d['skill'][m][0]) for m in ['Slow','Immediate','Direct']]]
      for c in CASES for k in ['practiced','swap','changed','first64','late'] for d in [data[c][k]]])
records={s:json.loads((BASE/'examples'/f'{s}.json').read_text()) for s in SEEDS}
render(BASE,plot('Store'),dict(names=METHODS,records=records),other=plot('Queue'),trace=trace(),effects=effects,
       access=access,feedback=feedback,timing=timing,contrasts=contrast,periods=periods)
