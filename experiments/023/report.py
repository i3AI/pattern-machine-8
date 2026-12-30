"""Replay measured switches and compare the actual and hidden endpoints."""
import json
import numpy as np
from run import BASE,SEEDS,DOMAINS,METHODS,stream,SIZE
from score import load,age
from diagnose import weights
from reports.notebook import render,table

result=json.loads((BASE/'summary.json').read_text())['results']
diagnostic=json.loads((BASE/'diagnostic.json').read_text())
names=[m.capitalize() for m in METHODS]
names[7]='Reader 12'


def recovery():
    parts=['''<svg xmlns="http://www.w3.org/2000/svg" width="560" height="308" viewBox="0 0 560 308" role="img">
<title>Forecast error saved and exact alignment accuracy after a hidden phase switch. Equal mean of the two transfer directions.</title>
<rect width="560" height="308" fill="#eff4ef" rx="7"/><g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38">
<text x="17" y="26" font-size="19" font-weight="bold">After the hidden window moves</text>
<path d="M18 51h26" stroke="#006e6a" stroke-width="3"/><text x="50" y="56">Error saved</text>
<path d="M174 51h26" stroke="#b84425" stroke-width="3" stroke-dasharray="6 3"/><text x="208" y="56">Exact window</text>''']
    x=lambda t:70+19.4*t
    y=lambda v:173-96*v
    for v in [1,.5,0,-.5]:
        parts.append(f'<path d="M70 {y(v)}h466" stroke="{("#738783" if not v else "#c8d5d0")}"/><text x="61" y="{y(v)+5}" text-anchor="end">{v:.0%}</text>')
    avg=np.mean([np.array(result[d]['means']['recovery']) for d in DOMAINS],0)
    for t in range(0,25,4):
        parts.append(f'<text x="{x(t)}" y="261" text-anchor="middle">{t}</text>')
    for j,color,style in [(1,'#006e6a',''),(11,'#b84425','stroke-dasharray="7 4"')]:
        pts=' '.join(f'{x(t):.1f},{y(v):.2f}' for t,v in enumerate(avg[:,j]))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3.5" {style}/>')
    parts.append('<text x="302" y="290" text-anchor="middle">Queries since the switch</text></g></svg>')
    return ''.join(parts)


def examples(seed,d):
    test=stream(seed,DOMAINS[1-DOMAINS.index(d)],True)
    a=load(seed,d)
    pred=a['test_pred']
    actual=a['test_phase'].astype(int)
    truth=test['phase']
    since=age(truth)
    y=test['y']
    err=((pred[:,0]-y)**2).mean(1)
    switches=np.flatnonzero(since==0)
    isolated=[t for t in switches if t>=25 and t+20<SIZE and since[t+20]==20 and since[t-1]>=12]
    worst=max(isolated,key=lambda t:err[t:t+12].sum())
    # Find a long settled segment with the largest number of wrong choices, then error.
    stable=np.flatnonzero(since>=37)-25
    count=np.convolve((truth!=actual[:,0]).astype(int),np.ones(26),'valid')
    losses=np.convolve(err,np.ones(26),'valid')
    failure=max(stable,key=lambda t:(count[t],losses[t]))
    for start in [isolated[0]-5,worst-5,failure]:
        take=np.arange(start,start+26)
        # 41 fast readings span all six candidate histories. One continuous excerpt.
        first=int(test['last'][start]-40)
        last=int(test['last'][start+25]+1)
        q=test['last'][take]
        histories=take[:,None]-np.arange(6)
        chosen=actual[histories,0]
        true=truth[histories]
        end=test['last'][histories]-chosen
        codes=test['lo'][end]
        coef=weights(a['states'][0,-1,0],codes.reshape(-1,6)).reshape(26,6,6)
        high=weights(a['states'][0,-1,1],test['hi'][take])
        actual_end=test['last'][histories]-true
        tlo=test['a'][actual_end]
        thi=test['b'][take]
        cost=((a['test_proposal'].astype(float)-y[:,None])**2).mean(2)
        prior=cost[take[:,None]-np.arange(1,13)].sum(1)
        assert (prior.argmin(1)==actual[take,0]).all()
        yield dict(start=int(start),age=since[take].tolist(),phase=actual[take].tolist(),
                   correct=true.tolist(),chosen=chosen.tolist(),x=test['x'][first:last].tolist(),
                   lo=codes.tolist(),hi=test['hi'][take].tolist(),lower=coef.tolist(),upper=high.tolist(),
                   realLow=tlo.tolist(),realHigh=thi.tolist(),cost=prior.tolist(),
                   pred=pred[take].tolist(),target=y[take].tolist())


def pct(x):
    return '—' if x is None else f'{x:.1%}'


def ci(g):
    return f'{100*g[0]:+.1f} [{100*g[1]:+.1f}, {100*g[2]:+.1f}]'


metrics,contrasts,tracking,failures,diagnoses,acquisition=[],[],[],[],[],[]
data={}
for d,r in result.items():
    rows=r['means']['phases']
    data[d]={s:list(examples(s,d)) for s in SEEDS}
    for i,m in enumerate(names):
        metrics.append([d,m]+[pct(v[i+1]) for v in rows])
    for j,v in enumerate(rows):
        name=['First 4','Last 4','All training','Blocks 13–24','Transfer','First 12','Settled'][j]
        tracking.append([d,name,f'{v[0]:,.1f}']+[pct(z) for z in v[11:15]]+[f'{v[15]:.2f}'])
    contrasts.append([d]+[ci(r['gaps'][k]) for k in ('rotated','random','flat','shared flat','soft','clock','old')])
    for i,row in enumerate(r['means']['blocks']):
        if i in [0,3,5,7,9,11,15,19,23]:
            acquisition.append([d,i+1]+[pct(row[k]) for k in [1,11,4,7,8]])
    for row in diagnostic[d]:
        if row['exact']<.1:
            failures.append([row['seed'],pct(row['exact']),pct(row['fraction'])]+
                         [pct(row[k]['share']) for k in ('actual','oracle')]+
                         [pct(row[k]['saved']) for k in ('actual','oracle','lagged')])
    diagnoses.append([d]+[pct(np.mean([row[k]['saved'] for row in diagnostic[d]])) for k in ('actual','oracle','lagged')])
render(BASE,recovery(),dict(names=names,records=data),
       metrics=table(['Train','Predictor','First 4','Last 4','All training','Blocks 13–24','Transfer','First 12','Settled'],metrics),
       contrasts=table(['Train','Rotated','Random','Flat','Shared flat','Soft','Clock','Reader 12'],contrasts),
       tracking=table(['Train','Window','Mean n','Search','Rotated','Random','Clock','Mean miss (ticks)'],tracking),
       failures=table(['Seed','Exact','Lag +1','Relevant','If forced','Search','If forced','Cue delayed'],failures),
       diagnoses=table(['Train','Search','Forced alignment','Cue delayed'],diagnoses),
       acquisition=table(['Train','Block','Search','Exact','Clock','Soft','Reader 12'],acquisition))
