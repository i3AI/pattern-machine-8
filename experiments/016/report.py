"""Assemble the paired-history evidence with no server or outside resources."""
import numpy as np
from reports.notebook import render,table
from run import BASE,DOMAINS,MODELS,SAMPLE,PACKET
from score import SEEDS,load,summarize,gain
names=['Trace','Replay','Recent only','Newer on ties','One slot','Live only','Unaided']
stats=[summarize(d) for d in DOMAINS]
assert all(v['replay']['passed'] for v in stats)
assert [v['trace']['passed'] for v in stats]==[False,True]
records={}
for d in DOMAINS:
    records[d]={}
    for s in SEEDS:
        pair=[]
        for h in (0,1):
            r=load(s,d,h)
            item={k:r[k].tolist() for k in ['pred','inputs','target','reading','lags']}
            item.update(gain=gain(r['future'].sum(2)).tolist(),bank=r['slots'].tolist(),
                        choice=r['picked'][:,:,SAMPLE//PACKET].tolist(),
                        held=(1-r['versions'].sum(3)/r['future'][:,-1,:].sum(1)[:,None,None]).tolist())
            pair.append(item)
        records[d][s]=pair

def pct(x):
    return f'{x:.2%}'


def ci(x):
    m,lo,hi=np.array(x)*100
    return f'{m:+.2f} ({lo:+.2f} to {hi:+.2f})'


overall=table(['Policy','Product · frequent','Rare','Equal mix','C','Sum · frequent','Rare','Equal mix','C'],
              [[n,*[pct(u[k]) for a in stats for u in
                     [*a['mean']['future'][:2],a['either'],a['mean']['future'][2]]]] for k,n in enumerate(names)])
counts=table(['Policy','Product · A + B','Frequent + C','Sum · A + B','Frequent + C'],
             [[n,*[a[key][k] for a in stats for key in ['early','final']]] for k,n in enumerate(names[:5])])
times=table(['Window','Product · trace','Replay','Sum · trace','Replay'],
            [[label,*[pct(a['mean']['phases'][k][j]) for a in stats for j in (0,1)]]
             for k,label in enumerate(['All 41 blocks','Initial A and B','Balanced returns','Unequal histories',
                                       'First two C blocks','All ten C blocks','Last two C blocks'])]+
            [[label,*[pct(a['mean']['fast'][k][j]) for a in stats for j in (0,1)]]
             for k,label in enumerate(['Frequent · first 128','Rare · first 128','C · first 128'])])
paired=table(['Comparison in points','Product · trace','Replay','Sum · trace','Replay'],
             [[label,*[ci(a[j]['paired'][k]) for a in stats for j in ('trace','replay')]]
              for k,label in [('recent','Minus recent'),('age','Minus newer on ties'),
                              ('other','Minus other memory method'),('sensitivity','Frequent minus rare')]])
turnover=table(['Policy','Products · additions','Slots used','Sums · additions','Slots used'],
               [[name,*[f"{a['mean'][k][j]:.2f}" for a in stats for k in ['turnover','occupancy']]]
                for j,name in enumerate(names[:5])])
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 260" width="540" height="260" role="img">
<title>How many seeds kept two working predictions after C in both histories?</title>
<rect width="540" height="260" rx="6" fill="#f0f5f2"/><g font-family="Helvetica,Arial,sans-serif" fill="#122e38">
<text x="16" y="28" font-size="18" font-weight="bold">Two useful predictions after learning C</text>
<text x="16" y="53" font-size="15">Seeds passing both histories · target 16 of 20</text>''']
for j,r in enumerate(stats):
    for k,color in enumerate(['#965025','#006e6a']):
        v=r['final'][k]
        y=77+92*j+35*k
        label=['Products','Sums'][j]+' · '+names[k]
        svg.append(f'<text x="16" y="{y+16}" font-size="16">{label}</text><rect x="177" y="{y}" width="280" height="21" fill="#dce7e2"/><rect x="177" y="{y}" width="{14*v}" height="21" fill="{color}"/><text x="519" y="{y+16}" text-anchor="end" font-size="15">{v} / 20</text>')
svg.append('<path d="M401 66V238" stroke="#122e38" stroke-width="2" stroke-dasharray="5 4"/></g></svg>')
render(BASE,''.join(svg),dict(runs=records,names=names,offset=SAMPLE.tolist(),
       failures=[a['replay']['failed_pair'] for a in stats]),overall=overall,counts=counts,times=times,
       paired=paired,turnover=turnover)
