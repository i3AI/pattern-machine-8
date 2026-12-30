"""Assemble measured charts, paired tables and offline block inspector."""
import json
import numpy as np
from reports.notebook import render,table
from run import BASE,SEEDS,CASES,METHODS,B,N,load
from score import WINDOWS,GROUPS

results=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
teal,rust,slate='#006e6a','#b84425','#415e6b'
def pct(v):return f'{v:.1%}'
def ci(v):return f'{v[0]:.2%} [{100*v[1]:.2f}, {100*v[2]:.2f}]'


def chart(title):
    return [f'''<svg xmlns="http://www.w3.org/2000/svg" width="540" height="345" viewBox="0 0 540 345" role="img">
<title>{title}</title><rect width="540" height="345" fill="#eef3ef" rx="9"/><g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="16">
<text x="18" y="31" font-weight="bold" font-size="21">{title}</text>''']


def trace():
    o=chart('A’s forecasts while its reader is offline')
    o.append('<rect x="176" y="82" width="112" height="188" fill="#cde5dd"/><text x="232" y="99" font-size="14" text-anchor="middle">A offline</text>')
    for i in [-50,0,50]:
        y=189-1.35*i
        ink='#51666a' if i==0 else '#c0cfc9'
        o.append(f'<path d="M64 {y}H512" stroke="{ink}"/><text x="58" y="{y+5}" text-anchor="end">{i}%</text>')
    for i in range(5):
        x=64+112*i
        o.append(f'<path d="M{x} 82V270" stroke="#b6c5bf" stroke-dasharray="4 4"/><text x="{x}" y="298" text-anchor="middle">{i*B}</text>')
    for x,m,c in [(50,2,rust),(210,5,slate),(360,0,teal)]:
        pts=' '.join(f'{64+3.5*(j+.5):.2f},{189-135*v[0][m]:.2f}' for j,v in enumerate(results['Ordered']['trace']))
        o.append(f'<path d="M{x} 59h28" stroke="{c}" stroke-width="4"/><text x="{x+35}" y="65">{METHODS[m]}</text><polyline fill="none" stroke="{c}" stroke-width="2.4" points="{pts}"/>')
    o.append('<text x="286" y="328" text-anchor="middle">Tick · error saved versus Local</text>')
    return ''.join(o)+'</g></svg>'


def transfer():
    o=chart('What transfers to the absent group?')
    o.append('<text x="18" y="59">Last 1,024 ticks of absence · error saved</text>')
    for k in [-80,-40,0,40,80]:
        x=288+1.85*k
        ink='#51666a' if k==0 else '#c0cfc9'
        o.append(f'<path d="M{x} 75V296" stroke="{ink}"/><text x="{x}" y="325" text-anchor="middle">{k}%</text>')
    for j,m in enumerate([0,1,5,2,4,3]):
        v,lo,hi=results['Ordered']['Absent']['ci'][0][m]
        y=85+j*35
        c=teal if m==0 else slate if v>0 else rust
        o.append(f'<text x="18" y="{y+15}">{METHODS[m]}</text><rect x="{288+185*min(0,v)}" y="{y}" width="{185*abs(v)}" height="19" fill="{c}"/><text x="523" y="{y+15}" text-anchor="end">{pct(v)}</text><path d="M{288+185*lo} {y+10}H{288+185*hi}M{288+185*lo} {y+4}v12M{288+185*hi} {y+4}v12" stroke="#122e38" stroke-width="1.5"/>')
    return ''.join(o)+'</g></svg>'


def examples(a):
    y=a['y'].reshape(N,3,4)[:,[0,2]]
    x=a['x'].reshape(N,3,4,2)[:,[0,2]]
    p=a['pred'].astype(float)
    excess=((p[:,0,0]-y[:,0])**2-(p[:,0,7]-y[:,0])**2).mean(1)
    first=2*B+int(np.where(a['schedule'][2*B:]<2)[0][0])
    worst=int(excess.argmax())
    out=[]
    for name,t in [('First return',2*B),('First active A',first),('Before change',B-4),('New law',B),
                   ('Mid absence',B+B//2),('Last offline',2*B-4),('Old law returns',3*B),
                   ('Worst A tick',worst),('Last block',N-4)]:
        k=t-t%4
        sl=slice(k,k+4)
        out.append(dict(name=name,start=k,focus=t-k,history=a['measured'][k-16:k].tolist(),
                x=x[sl].tolist(),y=y[sl].tolist(),p=p[sl].tolist(),d=a['schedule'][sl].tolist(),
                codes=a['packets'][sl,0].tolist(),actual=a['measured'][sl].tolist()))
    return out


def tables():
    overview,metrics,leads,contrasts,wins,energy=[],[],[],[],[],[]
    for case,r in results.items():
        for k,(a,b) in WINDOWS.items():
            v=r[k]
            overview.append([case,k,(b-a)*20,*[ci(t[0]) for t in v['ci']],pct(v['harm'][2][0])])
            for j,name in enumerate(METHODS):
                for g,group in enumerate(GROUPS):
                    metrics.append([case,k,group,name,f"{v['mse'][g][j]:.5f}",ci(v['ci'][g][j]),
                        pct(v['pooled'][g][j]),v['wins'][g][j],pct(v['harm'][g][j])])
            for i,stat in enumerate(v.get('lead',[])):
                leads.append([case,k,i+1,*[pct(q[0]) for q in stat['saved']],pct(stat['saved'][0][1]),pct(stat['saved'][0][5])])
        for k,v in r['contrasts'].items():contrasts.append([case,k,ci(v)])
        for k in ['All','Change','Reversal']:
            for m,(align,cost) in enumerate(diag[case][k]):
                energy.append([case,k,METHODS[m],f'{100*align:.2f}',f'{100*cost:.2f}',f'{100*(align-cost):.2f}'])
        if case=='Ordered':
            for s,a in zip(SEEDS,r['rows']):
                wins.append([s,*[pct(a[k]['saved'][0][0]) for k in ['Absent','First tick','First block']],
                       *[pct(min(x[j] for x in a['Final']['saved'][:2])) for j in [6,8]],'Miss' if s in r['failed'] else 'Pass'])
    return dict(overview=table(['Stream','Window','Ticks','A [95%]','C [95%]','Active [95%]','Active harm'],overview),
        metrics=table(['Stream','Window','Group','Method','MSE','Saved [95%]','Pooled','Wins / 20','Harm'],metrics),
        leads=table(['Stream','Window','Lead','A','C','Active','Joint A','Direct A'],leads),
        contrasts=table(['Stream','Shared difference','Estimate [95%]'],contrasts),
        wins=table(['Seed','A absent','A first tick','A first block','Old min','Live min','Joint criteria'],wins),
        energy=table(['Stream','Window','Method','Alignment','Energy','Net saved'],energy))


assert all(results['Ordered']['gates'].values())
assert [k for k,v in results['Scrambled']['gates'].items() if not v]==['active']
render(BASE,trace(),dict(names=METHODS,records={c:{s:examples(load(s,c)) for s in SEEDS} for c in CASES}),
       transfer=transfer(),**tables())
