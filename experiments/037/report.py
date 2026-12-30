import json
import numpy as np
from reports.notebook import render,table,bars
from run import BASE,SEEDS,METHODS,CASES,load,N,B
from score import WINDOWS,H,U,errors
from diagnose import visibility

res=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())['summary']
decision=res['decision']
scores=res['scores']['Ordered']
teal,rust,gray='#006e6a','#b84425','#415e6b'
def pct(v):return f'{v:.2%}'
def ci(v):return f'{pct(v[0])} [{100*v[1]:.2f}, {100*v[2]:.2f}]'


def differences():
    svg=['''<svg xmlns="http://www.w3.org/2000/svg" width="540" height="352" viewBox="0 0 540 352" role="img">
<title>When did memory help most?</title><rect width="540" height="352" rx="9" fill="#eef3ef"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38">
<text x="18" y="31" font-size="21" font-weight="bold">When did memory help most?</text>
<text x="18" y="60">Hidden sensor error saved · exploratory</text>''']
    for v in [0,10,20,30,40]:
        x=174+7.65*v
        svg.append(f'<path d="M{x} 82V285" stroke="#becfc9"/><text x="{x}" y="309" text-anchor="middle">{v}%</text>')
    for i,label in enumerate(['Neither','Earlier only','Recent only','Both']):
        a,b=diag[i]['saved'][:2]
        y=103+i*52
        x=174+765*a
        z=174+765*b
        svg.append(f'<text x="16" y="{y+5}">{label}</text><path d="M{x} {y}H{z}" stroke="#93b1a8" stroke-width="4"/><circle cx="{x}" cy="{y}" r="7" fill="{rust}"/><circle cx="{z}" cy="{y}" r="7" fill="{teal}" stroke="white"/>')
    for x,c,label in [(100,rust,'Project'),(315,teal,'Recall')]:
        svg.append(f'<circle cx="{x}" cy="333" r="7" fill="{c}"/><text x="{x+17}" y="338">{label}</text>')
    return ''.join(svg)+'</g></svg>'


def examples(a):
    hidden=errors(a)[4]
    t=np.arange(*WINDOWS['Absent'])
    code=visibility(a,t)
    gap=hidden[t,0]-hidden[t,1]
    def middle(k):
        indices=t[code==k]
        return indices[len(indices)//2]
    picks=[middle(j) for j in [1,2,0,3]]+[t[gap.argmax()],t[gap.argmin()],2*B,B,3*B,N-4]
    out=[]
    for v in picks:
        start=int(v//4*4)
        l=slice(start,start+4)
        h=slice(start-28,start+4)
        q=a['ref'][l]
        out.append(dict(t=start,focus=int(v-start),x=a['x'][l,:4].tolist(),y=a['y'][l,:4].tolist(),
                p=a['pred'][l,0].tolist(),ref=(a['ref'][h]-3).tolist(),end=a['end'][l].tolist(),
                side=a['labels'][a['ref'][h]].tolist(),labels=a['labels'][:4].tolist(),
                reading=a['y'][np.arange(start,start+4),q].tolist(),bx=a['x'][np.arange(start,start+4),q].tolist(),
                gain=a['gain'][start//4].tolist(),forecast=a['raw'][l].tolist()))
    return out


def tables():
    metrics,contrasts,individual,diagnosis=[],[],[],[]
    for case,stats in res['scores'].items():
        for k,v in stats.items():
            for j,m in enumerate(METHODS):
                metrics.append([case,k,m,f"{v['mse'][j]:.5f}",ci(v['ci'][j]),pct(v['pooled'][j]),v['wins'][j],pct(v['harm'][j])])
    for k,v in decision['contrasts'].items():contrasts.append([k,ci(v)])
    for i,(o,s) in enumerate(zip(res['rows']['Ordered'],res['rows']['Scrambled'])):
        seed=SEEDS[i]
        old=min(o['Final '+g]['saved'][7] for g in 'AC')
        d=s[U]['saved']
        individual.append([seed,*[pct(z) for z in o[H]['saved'][:3]],pct(o['First block A']['saved'][0]),
                      pct(old),pct(d[0]-d[5]),'Miss' if decision['failures'][str(seed)] else 'Pass'])
    for k,v in enumerate(diag):
        diagnosis.append([['Neither','Earlier only','Recent only','Both'][k],v['count'],*map(pct,v['saved'][:3]),ci(v['gap'])])
    return dict(metrics=table(['Stream','Window and group','Method','MSE','Saved [95%]','Pooled','Wins /20','Harm'],metrics),
            contrasts=table(['Ordered comparison','Difference [95%]'],contrasts),
            individual=table(['Seed','Hidden Project','Recall','Teach','Return block','Old min','Shuffled gap','Project joint'],individual),
            diagnosis=table(['Reading available','Ticks','Project','Recall','Teach','Recall gain [95%]'],diagnosis))


assert all(decision['gates'].values()) and not decision['simple']
assert [k for k,v in decision['alternatives'].items() if not v]==['Recall','Teach']
thumb=bars('What reaches an absent group?',[(METHODS[j],scores[H]['ci'][j][0],teal if j in [1,2] else rust if j==0 else gray)
                                       for j in [3,4,0,1,2,10]],maximum=.6,percent=True)
records={c:{s:examples(load(s,c)) for s in SEEDS} for c in CASES}
render(BASE,thumb,dict(records=records,names=METHODS),differences=differences(),**tables())
