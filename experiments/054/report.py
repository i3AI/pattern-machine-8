from score import *
from reports.notebook import render,table

data=json.loads((BASE/'summary.json').read_text())
teal='#006e6a'
red='#b84425'
blue='#56758b'
ink='#122e38'
names={c+str(n):f'{c} · {n}' for c in CASES for n in SIZES}


def svg(w,h,title):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>{title}</title><rect width="{w}" height="{h}" rx="8" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="{ink}">'
def label(x,y,t,anchor='start',size=15):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
def line(path,color,width=1):
    return f'<path d="{path}" stroke="{color}" fill="none" stroke-width="{width}"/>'
def plot(k,title):
    s=svg(540,282,title)+label(16,31,title,size=19)
    x=lambda v:201+1030*v
    for v in [-.08,0,.1,.2]:
        s+=line(f'M{x(v)} 55V240','#829989' if v==0 else '#cad9d3')+label(x(v),264,str(v),'middle')
    for j,(name,d) in enumerate(data.items()):
        v,l,h=d['joint']['advantage'][k][:3]
        y=79+44*j
        s+=label(12,y+5,names[name])+line(f'M{x(0)} {y}H{x(v)}',teal if v>=0 else red,18)
        s+=line(f'M{x(l)} {y}H{x(h)}m0 -6v12M{x(l)} {y-6}v12',ink,1.5)+label(529,y+5,f'{v:+.4f}','end')
    return s+'</g></svg>'


def timeline():
    s=svg(992,480,'Mean squared cost in 128-decision windows')
    for i,(name,d) in enumerate(data.items()):
        x=48+i%2*490
        y=196+i//2*237
        s+=label(x,y-164,names[name],size=19)
        s+=f'<rect x="{x+312}" y="{y-150}" width="52" height="150" fill="#f4d8c6"/>'
        for v in [0,.4,.8]:
            s+=line(f'M{x} {y-185*v}h416','#bacac3')+label(x-6,y+5-185*v,v,'end',13)
        for k in [0,1536,J,D]:s+=label(x+416*k/D,y+22,k,'middle',13)
        for k,color in [(3,'#72827b'),(5,blue),(6,red),(0,teal)]:
            pts=' '.join(f'{x+13*t+6.5},{y-185*z:.2f}' for t,z in enumerate(d['curve'][k]))
            s+=f'<polyline points="{pts}" stroke="{color}" stroke-width="2.5" fill="none" stroke-dasharray="{"4 3" if k==5 else "none"}"/>'
    return s+'</g></svg>'


def example(s,c,n):
    a=load(s,c,n)
    f=feedback(s,c,n)
    records=[]
    for j,t in enumerate([J-1,J,R-1,R]):
        row=dict(time=t,goal=a['goal'][t]*a['mask'][t]*.7,state=f['states'][j],fast=f['sample'][j],
                 tick=f['first'][j],link=a['link'][t//32],slope=a['slope'][t//32])
        row.update({k:a[k][t] for k in ['act','pred','mean']})
        records.append({k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in row.items()})
    return dict(W=a['W'].tolist(),moments=records)


def ci(v,scale=1,digits=4):
    return f'{scale*v[0]:+.{digits}f} [{scale*v[1]:+.{digits}f}, {scale*v[2]:+.{digits}f}]'
def mean(v):return f'{v[0]:.4f}'
def pct(v):return f'{v[0]:.1%}'
def comparison(keys,controls):
    return table(['Setting','Period','Compare with','Cost saved [95% interval]','Wins','Median','Worst','Seed'],
      [[names[c],title,k,ci(v),f'{v[3]}/20',f'{v[4]:+.4f}',f'{v[5]:+.4f}',v[6]]
       for c,d in data.items() for z,title in keys for k in controls for v in [d[z]['advantage'][k]]])


contrast=comparison([('joint','First probes')],METHODS[1:6])
periods=comparison([('first','First actual'),('jointRun','Joint period')],METHODS[1:6])
single=comparison([('before','Before'),('after','Return'),('firstBack','First back')],['Idle','Random','Dense'])
levels=table(['Setting','Contested share','Saved vs One, contested','Saved vs One, clear','Motors used','One uses'],
 [[names[k],pct(d['extra']['conflict']),ci(d['conflict']['advantage']['One']),ci(d['clear']['advantage']['One']),
   *[f"{d['joint']['motors'][m][0]:.2f}" for m in METHODS[:2]]] for k,d in data.items()])
quality=table(['Setting','Links found','On return','Fast MSE','Corrected MSE','Saved % [95% interval]'],
 [[names[k],pct(e['coverage']),pct(e['returnCoverage']),f"{e['fast'][0]:.5f}",f"{e['corrected'][0]:.5f}",
   ci(e['feedback'],100,2)] for k,d in data.items() for e in [d['extra']]])
costs=table(['Setting','Period',*METHODS],[[names[k],p,*[mean(v) for v in d[p]['cost'].values()]]
     for k,d in data.items() for p in ['solo','before','joint','first','jointRun','after','firstBack','back','life']])
records={c+str(n):{s:example(s,c,n) for s in SEEDS} for c in CASES for n in SIZES}
render(BASE,plot('One','Cost saved over acting on one request'),dict(names=METHODS,records=records),
       alternative=plot('Dense','Cost saved over the fully connected fit'),timeline=timeline(),
       levels=levels,quality=quality,contrast=contrast,periods=periods,single=single,costs=costs)
