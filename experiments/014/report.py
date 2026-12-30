"""Build an offline comparison of live and original consumers."""
import numpy as np
from reports.notebook import render,table
from run import BASE,DOMAINS,MODES,B,SAMPLE
from score import SEEDS,load,summarize,metrics

names=['Anchor','Moving','Lock','Latest','Calendar','Informed']
groups=['Signs · now','Signs · late','Angles · now','Angles · late']
records={}
stats=[]
diagnostics=[]
pick=[0,5,10,15]
for d in DOMAINS:
    records[d]={}
    for m in MODES:
        records[d][m]={}
        summary=summarize(d,m)
        stats.append(summary)
        assert not summary['passed'] and not summary['uninterrupted']
        for s in SEEDS:
            a=load(s,d,m)
            v=metrics(a)
            diagnostics.append(v['original'])
            row={key:a[key][...,pick,:].tolist() for key in
                 ('input','reading','target','alone','pred','original','sent')}
            row.update(onset=int(a['onset']),lag=a['lag'].tolist(),live=v['live'].tolist(),
                       old=v['old'].tolist(),first=v['first'].tolist(),
                       enabled=(a['active']!=0).any(2).tolist(),
                       trial=(1-a['test_mse'][:,0]/a['ref']).tolist(),
                       new=(np.any(a['active'][1:,0]!=a['active'][:-1,0],1)&
                            np.any(a['active'][1:,0]!=0,1)).tolist()+[False])
            records[d][m][s]=row
old=np.stack(diagnostics)
assert (old[:,1,0]>=.30).sum()==46
assert ((old[:,1,0]>=.30)&(old[:,4,0]>=.30)).sum()==45
assert (old[:,3,0]>=.30).sum()==0
assert (old[:,4,1]<0).sum()==64


def pct(x):
    return f'{x:.2%}'

def ci(x):
    m,lo,hi=np.array(x)*100
    return f'{m:+.2f} ({lo:+.2f} to {hi:+.2f})'

overall=table(['All 32 blocks',*groups],
              [[name,*[pct(r['saved'][0][i]) for r in stats]] for i,name in enumerate(names)])
windows=table(['Anchor · deployed',*groups],[[label,*[pct(r['saved'][i][0]) for r in stats]]
              for i,label in enumerate(['Full lifetime','Before interruption','Interruption','First return','Later return'])])
first=table(['First reader',*groups],[[label,*[pct(r['original'][i][j]) for r in stats]]
            for j,name in enumerate(names[:3]) for i,label in [(1,name+' · before'),(4,name+' · later')]])
uncertainty=table(['Anchor minus',*groups],[[label,*[ci(r[k]) for r in stats]] for k,label in
                 [('latest','Latest'),('calendar','Calendar'),('lock','Lock'),('moving','Moving · first reader, later')]])
counts=table(['Runs saving ≥30%',*groups],[[label,*[r['live_count'][i][0] for r in stats]]
              for i,label in [(1,'Live · before'),(3,'Live · first return'),(4,'Live · later')]]+
             [[name+' · first reader both',*[r['both'][k] for r in stats]] for k,name in enumerate(names[:3])])
def timing(r,key,j):
    a=r[key][j]
    delay='—' if a['median'] is None else f"{a['median']:.2f}"
    return f"{delay} ({len(a['censored'])})"
timings=table(['Blocks to use (missed)',*groups],
              [[name+' · '+label,*[timing(r,k,j) for r in stats]]
               for j,name in enumerate(names) for k,label in [('acquisition','start'),('recovery','return')]])
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 532 262" width="532" height="262" role="img">
<title>Anchored first reader and moving first reader after a four-block interruption</title>
<rect width="532" height="262" fill="#f0f5f2" rx="7"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="15">
<text x="16" y="28" font-size="18" font-weight="bold">Can the first reader still use the code?</text>
<rect x="322" y="51" width="57" height="154" fill="#f7dece"/>
<text x="350" y="64" font-size="13" text-anchor="middle">Gap</text>''']
for v in [.4,.2,0,-.2]:
    y=145-200*v
    svg.append(f'<text x="46" y="{y+5}" text-anchor="end">{v:.0%}</text><path d="M51 {y}H508" stroke="#becac8"/>')
for k,c,dash in [(0,'#006e6a','none'),(1,'#b84425','5 4')]:
    pts=[(58+14.25*i,145-200*a[k]) for i,a in enumerate(stats[3]['old'])]
    coords=' '.join(f'{x},{y:.2f}' for x,y in pts)
    svg.append(f'<polyline fill="none" stroke="{c}" stroke-width="3" stroke-dasharray="{dash}" points="{coords}"/>')
    for x,y in pts:
        svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="2.3" fill="{c}"/>')
svg.append('''<text x="52" y="220">Block 0</text><text x="350" y="220" text-anchor="middle">19–22</text>
<text x="505" y="220" text-anchor="end">31</text>
<text x="15" y="247" fill="#006e6a">● Align to first acceptance</text>
<text x="278" y="247" fill="#b84425">– – Align to previous block</text></g></svg>''')
render(BASE,''.join(svg),dict(runs=records,names=names,offset=SAMPLE[pick].tolist(),
       worst=[r['worst'] for r in stats]),overall=overall,windows=windows,first=first,
       uncertainty=uncertainty,counts=counts,timings=timings)
