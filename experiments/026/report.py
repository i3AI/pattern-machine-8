"""Offline combination explorer and measured comparisons for experiment 026."""
import json
import numpy as np
from reports.notebook import render,table
from score import BASE,LABELS,METHODS,WORLDS,SEEDS,WINDOWS,N,RETURN,load,endings
from diagnose import file

main=json.loads((BASE/'summary.json').read_text())['results']
extra=json.loads((BASE/'diagnostic.json').read_text())
pct=lambda v:'—' if v is None else f'{v:.1%}'


def thumb():
    out=['''<svg role="img" xmlns="http://www.w3.org/2000/svg" width="546" height="323" viewBox="0 0 546 323">
<title>Content error saved relative to copying the last reading. The dashed line marks 30 percent.</title>
<rect width="546" height="323" fill="#eef3ef" rx="9"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="16">
<text x="18" y="29" font-size="20" font-weight="bold">Does the learner know both rules?</text>
<rect x="18" y="47" width="14" height="14" fill="#006e6a"/><text x="40" y="60">Tones</text>
<rect x="124" y="47" width="14" height="14" fill="#b84425"/><text x="146" y="60">Paths</text>''']
    for v in [0,30,60,90]:
        x=161+v*3.25
        out.append(f'<path d="M{x} 78V288" stroke="#829993" stroke-dasharray="{4 if v==30 else 0}"/><text x="{x}" y="309" text-anchor="middle">{v}%</text>')
    for j,k in enumerate([0,1,2,3]):
        y=84+52*j
        out.append(f'<text x="18" y="{y+22}">{LABELS[k]}</text>')
        for h,d in enumerate(WORLDS):
            m,l,u=main[d]['bounds'][k]
            color=['#006e6a','#b84425'][h]
            y0=y+18*h
            out.append(f'<rect x="161" y="{y0}" width="{325*m}" height="14" fill="{color}"/><path d="M{161+325*l} {y0+7}H{161+325*u}" stroke="#122e38" stroke-width="2"/><text x="530" y="{y0+13}" text-anchor="end">{pct(m)}</text>')
    return ''.join(out)+'</g></svg>'


def examples(s,d):
    a=load(s,d)
    with np.load(file(s,d)) as data:
        rec=data['forecast']
        old=data['hit']
        hit=data['changed']
    x=a['x']
    t,j=endings(a)
    orig=a['content'][j.clip(min=0),0]+x[t]
    error=((orig-x[t+1])**2).mean(1)
    def worst(w):
        ix=np.arange(len(j))[w]
        return ix[error[ix].argmax()]
    ticks=np.r_[0,a['durations'].cumsum()]
    ids=[*range(N,N+8),*range(RETURN,RETURN+8),worst(WINDOWS[2]),worst(WINDOWS[5])]
    for r in ids:
        b=ticks[a['begins'][r]]
        e=t[r]
        i=j[r]
        row=np.vstack((a['content'][i],rec[i]))
        h=a['trace'][i]
        yield dict(seq=int(r)+1,begin=int(b),end=int(e),pair=a['combos'][r].tolist(),
                   source=int(a['source'][i]),slot=int(a['slots'][i]),hit=bool(old[r]),other=bool(hit[r]),
                   due=bool(e in a['due']),z=a['z'][i].tolist(),reader=a['reader'][i].tolist(),
                   trace=h[h>=0].tolist(),x=x[b:e+1].tolist(),pred=(x[e]+row).tolist(),
                   target=x[e+1].tolist(),cue=int(ticks[a['begins'][r]+4]-b),
                   timed=(x[e]+row[0]*a['gains'][e//128,0]*(e in a['due'])).tolist())


scores=[]
diff=[]
diag=[]
cost=[]
raw=[]
samples={}
for d,r in main.items():
    samples[d]={s:list(examples(s,d)) for s in SEEDS}
    m=r['means']
    cost.append([d]+[f'{n:,.1f}' for n in m['cost']])
    for i,k in enumerate(METHODS):
        scores.append([d,k]+[pct(row[i]) for row in m['saved']])
    for k,(v,l,u) in r['gains'].items():
        diff.append([d,k]+[f'{x*100:+.2f}' for x in [v,l,u]])
    a=extra[d]
    for j,label in enumerate(LABELS):
        v,l,u=r['bounds'][j]
        raw.append([d,label,int(np.sum(np.array(r['rows']['counts'])[:,j])),
                    f"{m['loss'][j][0]:.4f}",f"{m['loss'][j][-1]:.4f}",pct(v),pct(l),pct(u)])
        if j<7:
            diag.append([d,label,pct(a['mean'][0][j]),pct(a['mean'][1][j]),pct(v),pct(a['average'][j]),
                         f"{a['delta'][j]*100:+.1f} [{a['ci'][j][0]*100:+.1f}, {a['ci'][j][1]*100:+.1f}]"])
render(BASE,thumb(),dict(names=[*METHODS,'Recency*'],records=samples),
       scores=table(['World','Method',*LABELS],scores),
       raw=table(['World','Window','Count','Shared MSE','Copy MSE','Saved','Lower','Upper'],raw),
       changes=table(['World','Shared minus','Points','Lower','Upper'],diff),
       diag=table(['World','Ending','Cue kept','Cue recent','Shared','Recency','Δ points [95%]'],diag),
       cost=table(['World','Arrivals','Due','Shared keys','Long keys','Trace reads','Due / 8','Freeze tick'],cost))
