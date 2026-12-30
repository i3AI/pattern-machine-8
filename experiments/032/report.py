"""Render registered comparisons, a recorded route inspector and switch analysis."""
import json
import numpy as np
from reports.notebook import render,table
from run import BASE,B,N,SEEDS,CELLS,WINDOWS,METHODS,load

results=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
pct=lambda x:f'{x:.1%}'
def ci(v):
    return f'{100*v[0]:+.1f} [{100*v[1]:+.1f}, {100*v[2]:+.1f}]'


def head(title):
    return [f'''<svg xmlns="http://www.w3.org/2000/svg" width="550" height="350" viewBox="0 0 550 350" role="img">
<title>{title}</title><rect width="550" height="350" rx="9" fill="#eef3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38"><text x="16" y="30" font-size="20" font-weight="bold">{title}</text>''']


def plot():
    o=head('Missing reading · error saved over all ticks')
    for tick in [-60,-30,0,30]:
        x=307+tick*3
        o.append(f'<path d="M{x} 57V306" stroke="{"#415e6b" if not tick else "#cad6cf"}"/><text x="{x}" y="333" text-anchor="middle">{tick}%</text>')
    for i,w in enumerate(['Waves','Store']):
        y=72+133*i
        o.append(f'<text x="17" y="{y-6}" font-weight="bold">{"Reservoir" if i else "Waves"}</text>')
        for j,(m,c) in enumerate(zip([0,5,1,2],['#006e6a','#415e6b','#b84425','#915b45'])):
            v,l,h=results[w+' Connected']['All']['bounds'][m]
            t=y+25*j
            o.append(f'<text x="17" y="{t+13}" fill="{c}">{METHODS[m]}</text><rect x="{307+min(0,300*v)}" y="{t}" width="{300*abs(v)}" height="15" fill="{c}"/><text x="530" y="{t+13}" text-anchor="end">{pct(v)}</text><path d="M{307+l*300} {t+7}H{307+h*300} M{307+l*300} {t+3}v9 M{307+h*300} {t+3}v9" stroke="#122e38" stroke-width="1.5"/>')
    return ''.join(o)+'</g></svg>'


def trace():
    o=head('Waves · after the first route change')
    a=np.array(diag['Waves Change']['mean'])
    for v in [-150,-100,-50,0,50]:
        y=126-v
        o.append(f'<path d="M71 {y}H525" stroke="{"#415e6b" if v==0 else "#cad6cf"}"/><text x="63" y="{y+5}" text-anchor="end">{v}%</text>')
    for i in range(5):
        o.append(f'<text x="{71+113.5*i}" y="304" text-anchor="middle">{i*512}</text>')
    for j in [1,2,0]:
        c=['#006e6a','#b84425','#415e6b'][j]
        x=[20,148,326][j]
        name=['Check','Previous route','New route'][j]
        o.append(f'<rect x="{x}" y="45" width="15" height="15" fill="{c}"/><text x="{x+22}" y="58">{name}</text>')
        pts=' '.join(f'{71+454*(t+.5)/16},{126-v*100}' for t,v in enumerate(a[:,j]))
        dash='stroke-dasharray="7 3"' if j==0 else ''
        o.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3.5" {dash}/>')
    o.append('<text x="294" y="334" text-anchor="middle">Ticks from switch</text>')
    return ''.join(o)+'</g></svg>'


def samples(a):
    p=a['pred'].astype(float)
    y=a['target']*.3
    error=((p[:,0]-y)**2-y**2).mean(1)
    out={}
    for w,(start,stop) in list(WINDOWS.items())[1:]+[('After change',(B+128,B+1024)),('After return',(2*B+128,2*B+1024))]:
        ix=np.arange(start,stop,(stop-start)//12)[:12]
        ix=np.r_[ix,start+error[start:stop].argmax()]
        view=[]
        for t in ix:
            side,k,probe=a['schedule'][t]
            scores=a['scores'][t].astype(float)
            assert np.allclose(((p[t,0]-y[t])**2-y[t]**2).mean(),error[t])
            view.append(dict(t=int(t),side=int(side),x=(a['samples'][t,0]*.3).tolist(),target=y[t].tolist(),
                             next=(a['samples'][t+1,0]*.3).tolist() if t+1<N and a['schedule'][t+1,0]!=side else None,
                             probe=int(probe),known=int(a['known'][t]),sel=a['choice'][t].tolist(),
                             roles=(a['ports'] ^ ((a['ports']<2)&(B<=t<2*B)).astype(int)).tolist(),
                             scores=[None if v<-1e5 else v for v in scores],pred=p[t].tolist()))
        out[w]=view
    return out


records={}
metrics,stats,verdict,activity,contrast,latency,traffic=[],[],[],[],[],[],[]
for cell in CELLS:
    key=' '.join(cell)
    label=key.replace('Store','Reservoir')
    r=results[key]
    records[key]={s:samples(load(s,*cell)) for s in SEEDS}
    allrow=r['All']
    verdict.append([label,20-len(r['failed']),ci(allrow['bounds'][0]),ci(allrow['next_bound']),
                    pct(allrow['freq'][0]),', '.join(k for k,t in r['gates'].items() if not t) or 'Pass'])
    for k,v in r['contrast'].items():
        contrast.append([label,k,ci(v)])
    for k in WINDOWS:
        v=r[k]
        stats.append([label,k,int(v['n']*20),int(round(v['resolved']*20)),*[pct(x) for x in v['saved'][2]],pct(v['edge'])])
        activity.append([label,k,pct(v['freq'][0]),pct(v['gated']),*[pct(x) if cell[1]!='Independent' else '—' for x in v['correct'][:3]]])
        for j,m in enumerate(METHODS):
            metrics.append([label,k,m,f"{v['mse'][j]:.4f}",pct(v['saved'][0][j]),pct(v['saved'][1][j]),
                            ci(v['bounds'][j]),f"{v['next_mse'][j]:.4f}",pct(v['next'][2][j])])
    a,b,c,d=r['counts']
    traffic.append([label,a,b,c,d,f'{24*(a+d)/(20*N):.2f}'])
for k,r in diag.items():
    fmt=lambda v:f"{int(np.median([x for x in v if x is not None]))} ({v.count(None)} missed)"
    latency.append([k.replace('Store','Reservoir'),*[pct(x) for x in r['mean'][0]],
                    f"{r['agreement'][0][2]:+.2f}",fmt(r['ready']),fmt(r['selected'])])

render(BASE,plot(),dict(names=METHODS,records=records),trace=trace(),
       verdict=table(['Condition','Wins / 20','Hidden % [95%]','Next % [95%]','Used route','Failed criteria'],verdict),
       contrasts=table(['Condition','Check minus','Points [95%]'],contrast),
       stats=table(['Condition','Window','Targets','Transitions',*METHODS,'Edge'],stats),
       metrics=table(['Condition','Window','Predictor','Hidden MSE','A→C','C→A','Weaker % [95%]','Next MSE','Next weaker'],metrics),
       activity=table(['Condition','Window','Check use','Gate direct use','Check correct','Echo correct','Link correct'],activity),
       traffic=table(['Condition','Probed','Checked','Reused','Additional','Query bits / tick'],traffic),
       latency=table(['Condition','Check','Previous','New','New alignment','Map ready','Route selected'],latency))
