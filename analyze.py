"""Reproduce metrics using the frozen protocol."""
import numpy as np, json,csv
from pathlib import Path
base=Path('experiments/001')
arms=['anchor','recent','aligned','naive','wire','anchorfreeze']
windows=dict(pre=(20,24),route=(34,44),changed=(66,72),returning=(84,96),first=(24,34),second=(44,66),third=(72,84),all=(20,96),moving=(44,60),late_move=(54,60))
def stats(rows):
    d={}
    for name,(a,b) in windows.items():
        rec=rows[a:b]
        for key in ('future','current','correct','refit','accessible','native'):
            y=np.mean([r[key] for r in rec],axis=0)
            if key in ('current','correct'):
                for j in range(3):d[f'{name}_{key}{j}']=float(y[j])
                y=y[-1] if key=='current' else y.min()
            d[f'{name}_{key}']=float(y)
    d['stable']=int(all(d[w+'_future']<=.30 and d[w+'_current']<=.10 and d[w+'_correct']>=.90 for w in list(windows)[:4]) and d['returning_future']-d['pre_future']<=.10)
    d['uninterrupted']=int(all(d[w+'_future']<=.35 for w in ('first','second','third')))
    for j,(a,b) in enumerate([(24,44),(44,72),(72,96)]):
        def good(r):return r['future']<=.35 and r['current'][-1]<=.10 and min(r['correct'])==1
        d[f'recovery{j}']=next((k-a for k in range(a,b-2) if all(good(r) for r in rows[k:k+3])),None)
    return d
def boot(x):
    v=np.random.default_rng(8).choice(x,(20000,len(x))).mean(1)
    return [float(np.mean(x)),*np.quantile(v,[.025,.975]).tolist()]
def export(path,rows):
    with open(path,'w') as f:
        o=csv.DictWriter(f,fieldnames=list(rows[0]));o.writeheader();o.writerows(rows)
def summarize():
    results=[];d={};curves={}
    for arm in arms:
        rec=[json.loads((base/'runs'/f'{s}_drift_{arm}.json').read_text()) for s in range(80100,80120)]
        assert all(len(rows)==96 for rows in rec)
        sl=[dict(seed=i,arm=arm,**stats(v)) for i,v in enumerate(rec,80100)]
        results.extend(sl)
        d[arm]={k:float(np.mean([r[k] for r in sl])) for k in sl[0] if k not in ['seed','arm'] and 'recovery' not in k}
        d[arm]['failed_seeds']=[r['seed'] for r in sl if not r['stable']]
        d[arm]['recovery']=[]
        for j in range(3):
            x=[v[f'recovery{j}'] for v in sl if v[f'recovery{j}'] is not None]
            d[arm]['recovery'].append([len(x),np.median(x).item() if x else None])
        curves[arm]=[dict(block=i,future=np.mean([v[i]['future'] for v in rec]),current=np.mean([v[i]['current'][2] for v in rec]),refit=np.mean([v[i]['refit'] for v in rec]),lower=np.mean([v[i]['correct'][:2] for v in rec]),upper=np.mean([v[i]['correct'][2] for v in rec])) for i in range(96)]
    for a in arms[1:]:
        d[a]['contrast']={}
        for k in ('all_future','route_future','changed_future','returning_future'):
            v=lambda b: np.array([r[k] for r in results if r['arm']==b])
            d[a]['contrast'][k]=boot(v(a)-v('anchor'))
    export(base/'seeds.csv',results);export(base/'timeline.csv',[dict(arm=k,**r) for k in arms for r in curves[k]])
    (base/'summary.json').write_text(json.dumps(d,indent=2))
    for a,m in d.items():
        print(a,'stable,continuous',m['stable'],m['uninterrupted'],'recovery',m['recovery'])
        for key in ['future','current','refit','correct']:
            print(key,np.round([m[j+'_'+key] for j in windows],3))
    return d,curves
if __name__=='__main__':summarize()
