"""Offline trace of which versions survived and which were used."""
from reports.notebook import render,table
from run import BASE,B,N,PACKET,DOMAINS
from score import SEEDS,load,summarize,metrics
import json
import numpy as np

names=['Two slots','One slot','No slots','Latest','Fixed A','Informed','Unaided']
stats=[summarize(d) for d in DOMAINS]
records={}
tie=[]
for d,r in zip(DOMAINS,stats):
    assert not r['passed'] and not r['immediate_pass']
    records[d]={}
    diff=[]
    for s in SEEDS:
        a=load(s,d)
        z=metrics(s,d)
        with np.load(BASE/'checks'/f'{s}_{d}.npz') as f:
            removal=int(f['removal'])
        replay=json.loads((BASE/'checks'/f'{s}_{d}.json').read_text())
        diff.append([replay['registered'],replay['reversed'],replay['tie']])
        row={k:a[k].tolist() for k in ['lags','events','changes','inputs','reading','target','pred','old']}
        transition=a['sample']//PACKET
        row.update(bank=a['stored'][:,0].tolist(),incumbent=z['incumbent'],removal=removal,
                   current=a['stored'][21,0][a['label']].tolist(),before=z['earlier'],
                   saved=z['original'].tolist(),replay=diff[-1][:2],
                   selected=a['selected'].transpose(1,0,2).reshape(3,-1)[:,transition].tolist())
        records[d][s]=row
    delta=np.array(diff)
    change=delta[:,1]-delta[:,0]
    tie.append([d.title(),int(delta[:,2].sum()),*[f'{x:.2%}' for x in delta.mean(0)[:2]],
                f'{change.min()*100:+.1f} to {change.max()*100:+.1f}'])
    assert r['distinct']==20 and r['kept']==2


def ci(a):
    m,lo,hi=np.array(a)*100
    return f'{m:+.2f} ({lo:+.2f} to {hi:+.2f})'


overview=table(['Policy','Product · all','A trained','B trained','Returns','Sum · all','A trained','B trained','Returns'],
               [[name,*[f'{v[k]:.1%}' for r in stats for v in r['mean']['main']]] for k,name in enumerate(names)])
pair=table(['Two slots minus','Products · pp','Sums · pp'],
           [[names[k],*[ci(r['paired'][key]) for r in stats]]
            for k,key in [(1,'one'),(2,'zero'),(3,'latest'),(5,'informed')]])
events=table(['Return window','Product · A','Product · B','Combined','Sum · A','Sum · B','Combined'],
             [[label,*[f'{v[i][0]:.1%}' for r in stats for v in [*r['mean']['per'],r['mean']['combined']]]]
              for i,label in enumerate(['First tick','First 32 ticks','First 128 ticks','Ticks 128–511'])])
switches=table(['World','Rule','Returns','Selected by 512','Median wait','Stored saving','Deployed saving'],
               [[d.title(),'AB'[i],r['events'][i],r['seen'][i],str(int(r['median'][i]))+' ticks',
                 f"{r['mean']['original'][i]:.1%}",f"{r['mean']['whole'][i]:.1%}"]
                for d,r in zip(DOMAINS,stats) for i in (0,1)])
sensitivity=table(['World','Exact ties','Original','Reversed','Per-run change · pp'],tie)
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 536 252" width="536" height="252" role="img">
<title>Forecast savings on A returns of stored versions from before and after learning B</title>
<rect width="536" height="252" fill="#f0f5f2" rx="7"/><g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="15">
<text x="16" y="28" font-size="18" font-weight="bold">What survived when rule A returned?</text>
<text x="16" y="53">Error saved by the stored A version on the same later ticks</text>''']
for i,r in enumerate(stats):
    for j,v in enumerate([r['mean']['earlier'],r['mean']['original'][0]]):
        y=78+92*i+35*j
        c=['#006e6a','#b84425'][j]
        label=['Products','Sums'][i]+' · '+['before B','after B'][j]
        svg.append(f'<text x="16" y="{y+17}">{label}</text><rect x="178" y="{y}" width="274" height="22" fill="#dce7e2"/><rect x="178" y="{y}" width="{v*365:.2f}" height="22" fill="{c}"/><text x="516" y="{y+17}" text-anchor="end" fill="{c}" font-weight="bold">{v:.1%}</text>')
svg.append('</g></svg>')
render(BASE,''.join(svg),dict(runs=records,names=names,worst=[r['worst'] for r in stats],
       offset=(a['sample'][0]-a['events'][0]).tolist(),B=B),overview=overview,pair=pair,events=events,
       switches=switches,sensitivity=sensitivity)
