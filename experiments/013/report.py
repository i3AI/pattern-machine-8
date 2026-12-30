"""Produce the standalone report, including measured stopping sequences."""
from reports.notebook import render, table
from run import BASE, DOMAINS, BATCH, CYCLES
from score import load, summarize, SEEDS
import numpy as np

names=['Learned benefit','Frozen benefit','Predicted error','Disagreement','Faint signal',
       'Random timing','Full feedback','Echo only','No checks','Every tick']
stats=[summarize(d) for d in DOMAINS]
assert all(r['passed'] and not r['failed'] for r in stats)
rows={}
for d in DOMAINS:
    rows[d]={}
    for s in SEEDS:
        r=load(s,d)
        gain=r['returned'][0]
        def example(start,end):
            valid=np.where((CYCLES>=start)&(CYCLES<end)&~r['explore'])[0]
            return int(valid[0])
        ix=np.array([example(k,k+32) for k in (256,512,768,992,1024,1056,1152,1280,1536,2016)]
                    + [1024+int(gain[1024:1280].argmin()),1024+int(gain[1024:1280].argmax())])
        data={k:r[k][ix].tolist() for k in ['state','before','after','truth','weak','reverse','available','explore']}
        for k in ('primary','answer','slow'):
            data[k]=(r[k][ix].astype(float)/10.5-3).tolist()
        data.update(cycle=(ix+1).tolist(),score=r['scores'][0,ix].tolist(),
                    wait=r['waits'][0,ix//BATCH,:7].tolist(),action=r['choice'][:,ix].T.tolist())
        rows[d][s]=data


def row(window,k):
    return [f"{r['saved'][window][k][j]:.2%}" for r in stats for j in (0,1)]


def interval(a):
    m,lo,hi=np.array(a)*100
    return f'{m:.2f} ({lo:.2f} to {hi:.2f})'


headers=['Policy','Signs · joint','Signs · B','Angles · joint','Angles · B']
overview=table(headers,[[name,*row(0,k)] for k,name in enumerate(names)])
time=table(['Window',*headers[1:]],[[label,*row(k,0)] for k,label in [
    (2,'Initial random · 1–256'),(3,'Before · 257–1,024'),(4,'Switch · 1,025–1,280'),
    (5,'Later · 1,281–2,048'),(1,'All · 1–2,048'),(6,'Clear reversals*'),(7,'Weak reversals*')]])
paired=table(['Learned minus',*headers[1:]],
             [[names[j]+(' · later' if j==1 else ''),*[interval(values) for r in stats for values in
               (r['late'] if j==1 else r['paired'][key])]]
              for j,key in [(5,'random'),(3,'surprise'),(4,'faint'),(2,'error'),(1,'frozen')]])
hit=table(['Requests','Signs · fresh','Weak + fresh','Angles · fresh','Weak + fresh'],
          [[names[k],*[f'{r[key][k]:.1%}' for r in stats for key in ('available','useful')]]
           for k in (0,2,3,4,5,6)])
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 257" width="520" height="257" role="img">
<title>Mean joint error savings in 128-cycle windows, signs</title>
<rect width="520" height="257" fill="#f0f5f2" rx="6"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="15">
<text x="17" y="28" font-weight="bold" font-size="18">Recovery after the sensor changes · signs</text>
<rect x="48" y="44" width="56" height="140" fill="#dfe9e4"/>''']
for v in [0,.02,.04,.06]:
    y=184-v*2200
    svg.append(f'<text x="39" y="{y+5}" text-anchor="end">{v:.0%}</text><path d="M48 {y}H496" stroke="#c7d2d0"/>')
svg.append('<path d="M272 43V185" stroke="#52676b" stroke-dasharray="4 4"/><text x="281" y="59">Switch</text>')
for j,c,dash in [(1,'#b84425','6 4'),(2,'#647885','3 4'),(0,'#006e6a','none')]:
    pts=[(62+i*28,184-a[j][0]*2200) for i,a in enumerate(stats[0]['series'])]
    coords=' '.join(f'{x},{y:.2f}' for x,y in pts)
    svg.append(f'<polyline fill="none" stroke="{c}" stroke-dasharray="{dash}" stroke-width="3" points="{coords}"/>')
    for x,y in pts:
        svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="3" fill="{c}"/>')
svg.append('''<text x="48" y="207">Start</text><text x="272" y="207" text-anchor="middle">1,024</text>
<text x="496" y="207" text-anchor="end">2,048 cycles</text>
<text x="22" y="239" fill="#006e6a">● Learned benefit</text>
<text x="185" y="239" fill="#b84425">– – Frozen</text>
<text x="301" y="239" fill="#526673">··· Predicted error</text></g></svg>''')
render(BASE,''.join(svg),dict(runs=rows,names=names,worst=dict(zip(DOMAINS,[r['worst'] for r in stats]))),
       overview=overview,time=time,paired=paired,hit=hit)
