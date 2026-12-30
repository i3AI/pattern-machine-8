"""Rebuild the offline timing report from scored records and matched examples."""
import json
import numpy as np
from reports.notebook import table,render
from run import BASE,MODELS,DOMAINS,SPEEDS,SEEDS,B
from score import load,LOCAL

data=json.loads((BASE/'summary.json').read_text())['results']
diag=json.loads((BASE/'diagnostic.json').read_text())
names=['Change + feedback','Raw steps','Every 8','Dense','True boundaries','Timing only','Late feedback','Local','Original listener']
keys=[(d,v) for d in DOMAINS for v in SPEEDS]
r=[data[d][v] for d,v in keys]
labels=['Signs · fast','Signs · slow','Angles · fast','Angles · slow']
assert [a['passed'] for a in r]==[False,True,True,True]
methods=[0,5,6,1,2,3,4,7,8]


def ci(a):
    m,lo,hi=np.array(a)*100
    return f'{m:+.2f} ({lo:+.2f} to {hi:+.2f})'


def row(label,key,i=0):
    return [label,*[f"{a['mean'][key][i]:.2%}" for a in r]]


def present(rows):
    return table(['Measurement',*labels],rows)


overall=present([row(names[k],'first',k) for k in methods]+[
    ['Local MSE',*[f"{a['mean']['mse'][LOCAL]:.4f}" for a in r]]])
clocks=present([row('Pulses / tick','first_rate'),row('Raw pulses / tick','first_rate',1),
                row('Boundaries caught','recall'),row('Correct pulses','precision'),
                *[[label,*[f"{a['mean'][key]:.2f}" for a in r]] for label,key in
                  [('Boundaries','onset_n'),('Missed boundaries','missed_n'),('Exact repeats missed','hidden_misses')]],
                ['False pulses',*[f"{a['mean']['false'][0]:.2f}" for a in r]],
                *[row(label,k) for label,k in [('All boundary ticks','onset'),('Caught','detected'),
                                              ('Missed','missed'),('Quiet ticks','quiet')]]])
paired=present([['Minus '+names[MODELS.index(k)],*[ci(a['margins'][k]) for a in r]]
               for k in ('timing','late','raw','fixed','dense','oracle','local')])
times=present([row('Familiar','familiar'),row('New speed','first'),row('After refits','later'),
               row('Timing after refits','later',5),row('Original after refits','later',8),
               ['Later advantage',*[ci(a['later']) for a in r]],
               ['Original · full test advantage',*[ci(a['frozen']) for a in r]]])
ablate=[]
for d in DOMAINS:
    z=np.array(diag['results'][d])
    a=z[:,:,1:].sum(2)
    for j,label in enumerate(['Neither','Source','Upper','Both']):
        g=((a[:,j,3:4]-a[:,j,:2])/a[:,j,2:3]).mean(0)
        f=((a[:,j,7]-a[:,j,1])/a[:,j,2]).mean()
        ablate.append([d.title(),label,*[f'{v*100:+.2f}' for v in (*g,f)]])
ablation=table(['Fast stream','Fits fixed at switch','Updating vs timing','Original vs timing',
                'Original vs frozen timing'],ablate)
traces=[]
for d,v in keys:
    excerpts=[]
    for s in SEEDS:
        a=load(s,d,v)
        area=np.arange(2*B+32,3*B-32)
        missed=area[a['onset'][area]&~a['pulses'][area,0]]
        assert len(missed)
        mse=((a['pred'][missed]-a['y'][missed,None])**2).mean(2)
        center=missed[(mse[:,0]-mse[:,LOCAL]).argmax()]
        t=slice(center-32,center+33)
        excerpt={k:a[k][t].tolist() for k in ('b','x','y','z','feedback','pred','onset','state')}
        excerpt.update(pulse=a['pulses'][t,0].tolist(),start=int(center-32-2*B),
                       savings=data[d][v]['per_seed'][str(s)]['first'],seed=s)
        excerpts.append(excerpt)
    traces.append(excerpts)
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 584 252" width="584" height="252" role="img">
<title>First block error saved by timing alone and added feedback, relative to the local model</title>
<rect width="584" height="252" rx="8" fill="#f0f5f2"/><g font-family="Helvetica,Arial,sans-serif" fill="#122e38">
<text x="16" y="29" font-size="18" font-weight="bold">Error saved at an unfamiliar speed</text>
<g font-size="15"><rect x="16" y="44" width="16" height="14" fill="#a4bdb8"/><text x="40" y="57">Timing only</text>
<rect x="154" y="44" width="16" height="14" fill="#006e6a"/><text x="178" y="57">Added by feedback</text>''']
for i,a in enumerate(r):
    m=a['mean']['first']
    x,y=136,76+i*36
    svg.append(f'<text x="16" y="{y+16}">{labels[i]}</text><rect x="{x}" y="{y}" width="{m[5]*540}" height="22" fill="#a4bdb8"/><rect x="{x+m[5]*540}" y="{y}" width="{(m[0]-m[5])*540}" height="22" fill="#006e6a"/><text x="559" y="{y+16}" text-anchor="end">{m[0]:.1%}</text>')
for i in range(4):
    x=136+108*i
    svg.append(f'<path d="M{x} 212v5" stroke="#51666a"/><text x="{x}" y="236" text-anchor="middle">{i*20}%</text>')
svg.append('</g></g></svg>')
render(BASE,''.join(svg),dict(names=names,order=methods,labels=labels,traces=traces),
       overall=overall,clocks=clocks,paired=paired,times=times,ablation=ablation)
