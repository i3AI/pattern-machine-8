import json
import numpy as np
from reports.notebook import table,render
from run import BASE,CASES,METHODS,B,N,SEEDS,load,readouts
from score import U,WINDOWS

res=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
decision=res['decision']
assert decision['winner'] is None
assert decision['worlds']['Fault']['Benefit']['miss']==['First tick']
teal,rust,gray='#006e6a','#b84425','#415e6b'
def pct(v):return f'{v:.2%}'
def ci(v):return f'{pct(v[0])} [{100*v[1]:.2f}, {100*v[2]:.2f}]'


def chart(probe=False):
    title='Whose reading does it take?' if probe else 'Do better choices travel to other sensors?'
    subtitle='Share of choices going to the designated sensor' if probe else 'Error saved on three readings never revealed'
    svg=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="548" height="373" viewBox="0 0 548 373" role="img">
<title>{title}</title><rect width="548" height="373" rx="8" fill="#eef3ef"/>
<g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="16">
<text x="16" y="30" font-size="21" font-weight="bold">{title}</text>
<text x="16" y="57">{subtitle}</text>''']
    unit=10 if probe else 20
    for k in range(4):
        x=120+110*k
        svg.append(f'<path d="M{x} 75V301" stroke="#c3d4cc"/><text x="{x}" y="323" text-anchor="middle">{unit*k}%</text>')
    for j,m in enumerate(METHODS):
        y=91+38*j
        svg.append(f'<text x="16" y="{y+6}">{m}</text>')
        for t,(c,color) in enumerate(zip(CASES,[teal,rust])):
            q=res['scores'][c]
            v=q['Late fault']['fault'][j] if probe else q[U]['ci'][j][0]
            length=11000*v/unit
            yy=y-14+15*t
            svg.append(f'<rect x="120" y="{yy}" width="{length:.2f}" height="12" fill="{color}"/><text x="{128+length:.2f}" y="{yy+11}" font-size="14">{v:.1%}</text>')
    for x,c,col in [(126,'Intact',teal),(317,'Fault',rust)]:
        svg.append(f'<rect x="{x}" y="346" width="26" height="11" fill="{col}"/><text x="{x+36}" y="358">{c}</text>')
    return ''.join(svg)+'</g></svg>'


def samples(a,c,i):
    z=readouts(a)
    y=a['y'].reshape(N,3,4)[:,[0,2]]
    gain=((z[:,:,1,0]-y[:,None,0])**2).mean(-1)
    extra=gain[:,4]-gain[:,0]
    t0=2*B
    out=[]
    sl=slice(t0-1024,t0)
    for t in [t0,sl.start+extra[sl].argmax(),sl.start+extra[sl].argmin(),B,B+127,t0-1,3*B-1,3*B,N-1]:
        t=int(t)
        group=int(a['end'][t]//8)
        # Include the four additional first-return queries only on that tick.
        views=[z[t,:,0,0],z[t,:,1,0],z[t,:,2,0],z[t,:,3,0],a['pred'][t]]
        if t==t0:views.extend(np.array(diag[c]['rows'][i]['pred']).transpose(1,0,2))
        out.append(dict(t=t,choice=a['pick'][t].tolist(),forced=int(a['ref'][t]-4),end=int(a['end'][t]),
            reserve=bool(a['reserve'][t]),bids=a['bids'][t].tolist(),reward=a['credit'][t,:,1].tolist(),
            fault=int(a['fault']),y=y[t].tolist(),x=a['x'][t].reshape(3,4,2)[[0,2]].tolist(),
            bx=a['x'][t,4:8].tolist(),by=a['y'][t,4:8].tolist(),p=np.array(views).tolist(),
            local=a['local'][t].reshape(2,4).tolist(),active=group))
    return out


def tables():
    stats,choices,gates,extra,adv,seed,comp=[],[],[],[],[],[],[]
    for c in CASES:
        r=res['scores'][c]
        for k,v in r.items():
            for j,m in enumerate(METHODS):
                if k in WINDOWS:
                    choices.append([c,k,m,*map(pct,v['share'][j]),pct(v['fault'][j]),f"{v['concentration'][j]:.3f}",f"{v['reward'][j]:.5f}"])
                else:
                    stats.append([c,k,m,f"{v['mse'][j]:.5f}",ci(v['ci'][j]),pct(v['pooled'][j]),v['wins'][j],pct(v['harm'][j])])
        for k,v in decision['worlds'][c].items():
            if k in METHODS[:2]:continue
            gates.append([c,k,ci(v['contrasts']['Random']),ci(v['contrasts']['Cycle']),v['count'],', '.join(v['miss']) or 'Pass'])
            for s,w in v['failed'].items():
                if w:seed.append([c,k,s,', '.join(w)])
        for k,v in diag[c]['pooled'].items():extra.append([c,k,*map(pct,v)])
        for k,v in decision['reserve'][c].items():
            comp.append([c,k if k!='Autonomous' else 'Observed reward',ci(v) if k!='Autonomous' else f'{v[0]:.5f} [{v[1]:.5f}, {v[2]:.5f}]'])
    for j,m in enumerate(METHODS):
        adv.append([m,*[pct(res['scores'][c]['Late fault']['fault'][j]) for c in CASES],ci(decision['avoid'][m])])
    return dict(stats=table(['Stream','Window and view','Rule','MSE','Saved [95%]','Pooled','Wins /20','Harm'],stats),
        choices=table(['Stream','Window','Rule','B1','B2','B3','B4','Designated','Concentration','Mean reward'],choices),
        gates=table(['Stream','Rule','vs Random [95%]','vs Cycle [95%]','Joint /20','Missed checks'],gates),
        extra=table(['Stream','Forced evidence',*METHODS],extra),failures=table(['Stream','Rule','Seed','Individual misses'],seed),
        avoid=table(['Rule','Intact','Fault','Reduction [95%]'],adv),
        reserve=table(['Stream','Comparison','Benefit minus Greedy [95%]'],comp))

records={c:{s:samples(load(s,c),c,i) for i,s in enumerate(SEEDS)} for c in CASES}
render(BASE,chart(),dict(names=METHODS,records=records),selection=chart(True),**tables())
