"""Offline presentation of paired measured forecasts and counterfactual probes."""
import json
import numpy as np
from reports.notebook import render,table
from run import BASE,SEEDS,CASES,METHODS,F,R,load
from score import WINDOWS,GROUPS

results=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
teal,rust='#006e6a','#b84425'

def start(title,sub):
    return [f'''<svg xmlns="http://www.w3.org/2000/svg" width="540" height="350" viewBox="0 0 540 350" role="img">
<title>{title}</title><rect width="540" height="350" fill="#edf3ef" rx="8"/><g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="16">
<text x="16" y="30" font-size="21" font-weight="bold">{title}</text><text x="16" y="56">{sub}</text>''']


def recovery():
    o=start('When the two signals disagree','A1 error saved versus Local · 128-tick windows')
    for i in [-200,-100,0,100]:
        y=162-.6*i
        color='#51666a' if i==0 else '#c3d2cc'
        o.append(f'<path d="M72 {y}H507" stroke="{color}"/><text x="64" y="{y+5}" text-anchor="end">{i}%</text>')
    for i in range(5):
        o.append(f'<text x="{72+108.75*i}" y="309" text-anchor="middle">{512*i}</text>')
    for k,(case,c) in enumerate(zip(CASES,[teal,rust])):
        x=90+211*k
        label=['World changed','Sensor changed'][k]
        o.append(f'<path d="M{x} 78h28" stroke="{c}" stroke-width="4"/><text x="{x+36}" y="83">{label}</text>')
        pts=' '.join(f'{72+435*(j+.5)/16},{162-60*v[0]}' for j,v in enumerate(results[case]['bins']))
        o.append(f'<polyline points="{pts}" stroke="{c}" fill="none" stroke-width="3.4"/>')
        for p in pts.split():
            a,b=p.split(',')
            o.append(f'<circle cx="{a}" cy="{b}" r="3.2" fill="{c}"/>')
    return ''.join(o)+'<text x="289" y="337" text-anchor="middle">Ticks since the ambiguous reading</text></g></svg>'


def effect():
    o=start('Which signal moves the prediction?','Response to flipping one signal in C · Sensor case')
    for j in (0,1):
        x=134+181*j
        o.append(f'<rect x="{x}" y="73" width="15" height="15" fill="{[teal,rust][j]}"/><text x="{x+22}" y="86">Signal {j+1}</text>')
    for j in range(3):
        x=137+156*j
        o.append(f'<path d="M{x} 102V294" stroke="#c3d2cc"/><text x="{x}" y="321" text-anchor="middle">{j*50}%</text>')
    for j,row in enumerate(diag['Sensor']['effect']):
        y=113+64*j
        o.append(f'<text x="16" y="{y+25}">{["Before","+1,024 ticks","+2,048 ticks"][j]}</text>')
        for k,v in enumerate(row):
            o.append(f'<rect x="137" y="{y+22*k}" width="{312*v}" height="16" fill="{[teal,rust][k]}"/><text x="519" y="{y+14+22*k}" text-anchor="end">{v:.1%}</text>')
    return ''.join(o)+'</g></svg>'


def example(s):
    a,b=[load(s,c) for c in CASES]
    assert np.array_equal(a['isolated'],b['isolated'])
    ts=[F+1]
    for j in range(16):
        k=F+j*128
        where=np.flatnonzero((b['z'][k:k+128,0]!=b['z'][k:k+128,1])&(np.arange(k,k+128)>F+1))
        ts.append(k+where[len(where)//2])
    ts.append(R+1023)
    for q in [a,b]:
        excess=((q['pred'][F+1:R,2,[0,5],0].astype(float)-q['y'][F+1:R,0,None])**2)
        ts.append(int(F+1+(excess[:,0]-excess[:,1]).argmax()))
    rows=[]
    for t in ts:
        assert np.array_equal(a['y'][t,8:],b['y'][t,8:])
        rows.append(dict(t=int(t),x=a['x'][t,0].tolist(),source=a['x'][t,8:].tolist(),donors=a['y'][t,8:].tolist(),
            labels=(a['labels'][t,8:]+1).tolist(),sign=a['z'][t].tolist(),y=[q['y'][t,0] for q in (a,b)],
            pred=[q['pred'][t,2,:,0].tolist() for q in (a,b)]))
    return dict(first=a['y'][F,0],initial=a['isolated'].tolist(),rows=rows)


def ci(v):return f'{v[0]:.2%} [{100*v[1]:.2f}, {100*v[2]:.2f}]'
summary,metrics,differences,recoveries,diagnosis=[],[],[],[],[]
for case,r in results.items():
    assert all(r['gates'].values())
    for k in [*WINDOWS,'Disagree']:
        v=r[k]
        summary.append([case,k,v['n'],ci(v['weak'][0]),ci(v['a1'][0]),f"{v['saved'][4][0]:.2%}",f"{v['saved'][2][1]:.2%}"])
        for j,m in enumerate(METHODS):
            metrics.append([case,k,m,*[f'{q[j]:.2%}' for q in v['saved']],*[f'{q[j]:.5f}' for q in v['mse']]])
    for k,v in r['contrast'].items():differences.append([case,k,ci(v)])
    for s,row in zip(SEEDS,r['rows']):
        recoveries.append([case,s,row['recovery'],row['Disagree']['n'],f"{row['Disagree']['saved'][3][0]:.1%}"])
    for t,(a,b) in zip([F,F+1024,R],diag[case]['effect']):diagnosis.append([case,t,f'{a:.2%}',f'{b:.2%}'])
render(BASE,recovery(),dict(names=METHODS,records={s:example(s) for s in SEEDS}),effect=effect(),
       summary=table(['Case','Window','Ticks','Weaker [95%]','A1 [95%]','A2–A4','Old C→A'],summary),
       metrics=table(['Case','Window','Method',*GROUPS,*[g+' MSE' for g in GROUPS[:-1]]],metrics),
       differences=table(['Case','Difference','Estimate [95%]'],differences),
       recoveries=table(['Case','Seed','Recovery offset','Disagreement ticks','A1 saved'],recoveries),
       diagnosis=table(['Case','State at tick','Signal 1','Signal 2'],diagnosis))
