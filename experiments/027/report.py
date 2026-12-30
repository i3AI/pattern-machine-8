"""Offline paired branch explorer and exact tables from 027 archives."""
import json
import numpy as np
from reports.notebook import render,table
from score import BASE,LABELS,METHODS,SEEDS,K,N,CELLS,load
from diagnose import file,NAMES

main=json.loads((BASE/'summary.json').read_text())['results']
extra=json.loads((BASE/'diagnostic.json').read_text())
names=[*METHODS,*[n+'*' for n in NAMES[1:]]]
pct=lambda v:'—' if v is None else f'{v:.1%}'
def interval(b):
    a,l,h=b
    return f'{100*a:+.1f} [{100*l:+.1f}, {100*h:+.1f}]'


def plot(conflict):
    mode='conflict' if conflict else 'aligned'
    title='When query meanings change' if conflict else 'When query meanings stay the same'
    svg=[f'''<svg role="img" xmlns="http://www.w3.org/2000/svg" width="560" height="330" viewBox="0 0 560 330"><title>{title}. Weaker rule savings by order.</title>
<rect width="560" height="330" rx="7" fill="#eef3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38">
<text x="18" y="32" font-size="21" font-weight="bold">{title}</text>
<rect x="19" y="49" width="14" height="14" fill="#ae4727"/><text x="42" y="62">Parts</text>
<rect x="128" y="49" width="14" height="14" fill="#006e6a"/><text x="151" y="62">Whole</text>
<text x="535" y="62" text-anchor="end">Weaker rule · error saved</text>''']
    for v in (-40,0,40,80):
        x=252+v*2.55
        color='#415e6b' if not v else '#cad6d2'
        svg.append(f'<path d="M{x} 79V294" stroke="{color}"/><text x="{x}" y="315" text-anchor="middle">{v}%</text>')
    for i,key in enumerate(k for k in main if mode in k):
        d,_,o=key.split()
        y=86+i*53
        label='Tones' if d=='tone' else 'Paths'
        svg.append(f'<text x="18" y="{y+23}">{label} · {o}</text>')
        for j,color in enumerate(('#ae4727','#006e6a')):
            v=main[key]['mean']['saved'][4][j]
            left=252+min(0,255*v)
            svg.append(f'<rect x="{left}" y="{y+18*j}" width="{255*abs(v)}" height="14" fill="{color}"/><text text-anchor="end" x="542" y="{y+13+18*j}">{pct(v)}</text>')
    return ''.join(svg)+'</g></svg>'


def probes(seed,cell):
    a=load(seed,*cell)
    with np.load(file(seed,*cell)) as b:
        fc=np.concatenate([a['forecast'][-32:],b['pred'][-32:,1:]],axis=1)
        gains=np.column_stack([a['probe_gain'],b['probe_gain'][:,1:]])
        z=b['state'][-32:,:2]
    x=a['x']
    stops=a['durations'].cumsum()
    for h in range(32):
        i=2*N+h
        start,end=a['starts'][i],a['stop'][i]
        times=stops[(stops>start)&(stops<=end)]-1
        assert times[-1]==end-1
        yield dict(pair=a['pairs'][i].tolist(),x=x[times].tolist(),ticks=(times-start).tolist(),
                   target=x[end].tolist(),pred=(x[end-1]+fc[h]).tolist(),gain=gains[h].tolist(),
                   z=a['state'][i,:2].tolist(),whole=z[h].tolist(),active=a['meta'][a['query'][i],4:].tolist())


primary,stats,raw,explore,cost,decision=[],[],[],[],[],[]
records={}
for cell in CELLS:
    key=' '.join(cell)
    r=main[key]
    q=extra[key]
    m=r['mean']
    records[key]={s:list(probes(s,cell)) for s in SEEDS}
    for j,name in enumerate(METHODS):
        primary.append([key,name]+[pct(row[j]) for row in m['saved']])
    for j,name in enumerate(NAMES):
        k=1 if j==0 else j+9
        explore.append([key,name]+[pct(row[j]) for row in q['mean']]+[f"{q['good'][k]} / {q['count']}"])
    for k,v in r['gains'].items():
        stats.append([key,k,interval(v)])
    for j in [0,1,2,3,5,6,7]:
        raw.append([key,LABELS[j],int(sum(row[0] for row in r['rows']['cost'])) if j==7 else (3840 if j<2 else 320),
                    f"{m['loss'][j][0]:.4f}",f"{m['loss'][j][1]:.4f}",f"{m['loss'][j][-1]:.4f}"])
    decision.append([key,20-len(r['failed']),interval(r['bounds'][4]),q['wins'],interval(q['joint']),
                     interval(q['fixed']),interval(q['broken'])])
    ch=m['cost']
    cost.append([key]+[f'{v:,.0f}' for v in ch[:5]]+[f'{v:.1f}' for v in ch[5:8]]+[pct(v) for v in ch[10:12]+ch[14:16]])
render(BASE,plot(False),dict(names=names,records=records),conflict=plot(True),
       primary=table(['Condition','Predictor',*LABELS],primary),
       raw=table(['Condition','Window','Forecasts','Parts MSE','Whole MSE','Copy MSE'],raw),
       stats=table(['Condition','Parts minus','Points [95%]'],stats),
       decisions=table(['Condition','Parts wins','Parts joint %','Whole wins','Whole joint %','Whole − fixed*','Whole − broken*'],decision),
       explore=table(['Condition','Predictor',*LABELS,'Right direction'],explore),
       cost=table(['Condition','Ticks','Arrivals','Due','Short keys','Long keys','Parts','Whole','Slots','Cue 1','Cue 2','Reader 1','Reader 2'],cost))
