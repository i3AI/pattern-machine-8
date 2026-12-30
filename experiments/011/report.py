"""Generate an offline view of the audited runs."""
import numpy as np
from pm8.credit import condition
from reports.notebook import render,table
from run import BASE, DOMAINS, SAMPLE, MODELS
from score import SEEDS,load,savings,summarize

names = ['Conditioned','Delayed partner','Direct error','Self prediction','Random maps',
         'Fixed after learning','No alignment','Supplied factors','Listener alone']
stats = [summarize(d) for d in DOMAINS]
assert all(a['passed'] and not a['failed'] for a in stats)
rows = {}
for d in DOMAINS:
    rows[d] = {}
    for seed in SEEDS:
        r = load(seed,d)
        item = {key:r[key][7:].tolist() for key in ('x','y','target','factor','sent','teacher')}
        item.update(lag=r['lag'].tolist(),pred=r['pred'].tolist(),gain=savings(r['mse']).tolist(),
                    probe=r['probe'].mean(-1).tolist())
        item['back'] = [[condition(e,z[0,j]).tolist() for j in (1,0)]
                        for e,z in zip(r['teacher'][7:],r['sent'][7:])]
        rows[d][seed]=item

def pct(x):
    return f'{x:.2%}' if abs(x)<.01 else f'{x:.1%}'


def ci(a):
    m,lo,hi=np.array(a)*100
    return f'{m:+.2f} ({lo:+.2f} to {hi:+.2f})'


gains=table(['Method','Signs · first','All six','Final','Angles · first','All six','Final'],
            [[name,*[pct(v) for r in stats for v in (
                r['trajectory'][0][j],r['pooled'][j],r['trajectory'][-1][j])]]
             for j,name in enumerate(names)])
paired=table(['Conditioned minus','Signs · pp','Angles · pp'],
             [[names[j],*[ci(r['paired'][MODELS[j]]) for r in stats]] for j in range(1,5)]+
             [['Fixed · all six',*[ci(r['vs_fixed']) for r in stats]]])

svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 264" width="540" height="264" role="img">
<title>How well each lower message encodes its hidden relationship during learning</title>
<rect width="540" height="264" fill="#f0f5f2" rx="7"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38">
<text x="18" y="27" font-size="18" font-weight="bold">Hidden relationship recovered from the code</text>''']
for v in (0,.5,1):
    y=197-136*v
    svg.append(f'<text x="56" y="{y+5}" text-anchor="end">{v:.0%}</text><path d="M68 {y}H500" stroke="#c1d0cb"/>')
for j in range(6):
    svg.append(f'<text x="{68+85*j}" y="222" text-anchor="middle">{j}</text>')
for d,r in enumerate(stats):
    for j,color in [(0,['#006e6a','#bd4b21'][d]),(2,'#637480')]:
        pts = [(68+85*i,197-136*v[j]) for i,v in enumerate(r['probe'][:6])]
        path = ' '.join(f'{x},{y:.2f}' for x,y in pts)
        dash='6 5' if d else 'none'
        svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>')
        for x,y in pts:
            svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="{3 if d else 5}" fill="{color}"/>')
svg.append('''<text x="17" y="249">Lower updates</text><text x="178" y="249" fill="#006e6a">● Signs</text>
<text x="273" y="249" fill="#bd4b21">┄ Angles</text><text x="379" y="249" fill="#637480">● Direct error</text></g></svg>''')
render(BASE,''.join(svg),dict(names=names,runs=rows,samples=SAMPLE.tolist(),
       worst=dict(zip(DOMAINS,[a['worst'] for a in stats]))),gains=gains,paired=paired)
