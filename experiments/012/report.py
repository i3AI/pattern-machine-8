"""Offline report with matched measurements for both original consumers."""
import json
import numpy as np
from reports.notebook import render,table
from run import BASE,DOMAINS,MODELS,GROUPS
from score import SEEDS,load,savings,summarize

names=['Feedback','Linear blend','Untouched','Bottom refit','Suggestion only','Stale forecast',
       'Delayed refit','Direct fusion','Slow only','Listener alone','Inverted forecast']
groups=['All readings','Weak','Clear','Clear reversals','Weak reversals']
stats=[summarize(d) for d in DOMAINS]
assert all(not v['passed'] and not v['gates']['direct'] and not v['gates']['clear_reversal'] for v in stats)
diag=json.loads((BASE/'diagnostic.json').read_text())
rows={}
for d in DOMAINS:
    rows[d]={}
    for i,s in enumerate(SEEDS):
        a=load(s,d)
        r={k:a[k].tolist() for k in ['lag','delay','sample','target','obs','sensors','pred','counts']}
        ix=a['sample']
        r.update(event=a['events'][ix].tolist(),weak=a['categories'][1,ix].tolist(),
                 gain=savings(a['mse']).tolist(),diag=diag[d][i])
        for k in ['codes','a','now']:
            r[k]=(a[k][...,ix,:].astype(float)/10.5-3).tolist()
        rows[d][s]=r


def ci(x):
    m,lo,hi=np.array(x)*100
    return f'{m:+.2f} ({lo:+.2f} to {hi:+.2f})'


def difference(k,ix):
    return [ci(a['paired'][k][ix][j]) for a in stats for j in range(2)]


overall=table(['Method','Signs · joint','Signs · B','Angles · joint','Angles · B'],
              [[label,*[f"{r['mean'][0][k][j]:.2%}" for r in stats for j in range(2)]]
               for k,label in enumerate(names)])
head=['Compared with','Signs · joint','Signs · B','Angles · joint','Angles · B']
detail=table(head,[[names[k],*difference(MODELS[k],0)] for k in [2,3,6,4,7,1]])
subsets=table(['Subset','Ticks per world','Signs · joint','Signs · B','Angles · joint','Angles · B'],
              [[label,f"{stats[0]['counts'][i]:,}",*difference('raw',i)] for i,label in enumerate(groups)])
assert stats[0]['counts']==stats[1]['counts']
checks=table(head,[[label,*difference('bottom',i)] for label,i in [('Bottom · weak',1),('Bottom · clear reversals',3)]])
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 242" width="540" height="242" role="img">
<title>Change in savings for the second consumer relative to untouched messages</title>
<rect width="540" height="242" fill="#f0f5f2" rx="7"/><g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="15">
<text x="18" y="27" font-weight="bold" font-size="18">Effect of feedback on the second listener</text>
<text x="18" y="51">Change in error saved vs. untouched code, percentage points</text>
<path d="M336 64V227" stroke="#648083" stroke-width="1.5"/>''']
for i,j in enumerate([1,3]):
    for k,r in enumerate(stats):
        y=70+86*i+34*k
        v=r['paired']['raw'][j][1][0]*100
        color='#006e6a' if v>0 else '#b84425'
        x=336+v*6.5
        label=('Weak' if not i else 'Clear reversal')+' · '+['signs','angles'][k]
        svg.append(f'<text x="18" y="{y+16}">{label}</text><rect x="{min(336,x):.2f}" y="{y}" width="{abs(v)*6.5:.2f}" height="21" fill="{color}"/><text x="523" y="{y+16}" text-anchor="end" fill="{color}" font-weight="bold">{v:+.1f}</text>')
svg.append('</g></svg>')
render(BASE,''.join(svg),dict(names=names,groups=groups,runs=rows,worst=dict(zip(DOMAINS,[r['worst'] for r in stats]))),
       overall=overall,detail=detail,checks=checks,subsets=subsets)
