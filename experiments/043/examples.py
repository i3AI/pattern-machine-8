import json
from run import *


def examples(a,n):
    get=lambda k:a[f'{n}_{k}']
    raw=get('raw')
    pos=get('mapping')
    y=raw[:,:,Q+7].astype(float)
    benefit=((get('Drawsample')-y)**2-(get('Asksample')-y)**2)[96:128]
    def extreme(j):
        t,i=np.unravel_index(j,benefit.shape)
        return int(t+96),int(i)
    rows=[]
    for t,i in [(31,0),(95,0),(96,0),(99,0),(127,0),(128,0),(159,0),
                extreme(benefit.argmin()),extreme(benefit.argmax())]:
        variants=[]
        for m in METHODS:
            ids=get(m+'links')[t,i]
            info=dict(peers=ids.tolist(),loc=pos[t,ids].tolist(),pred=float(get(m+'sample')[t,i]),
                      x=raw[t,ids,Q:Q+4].tolist())
            if t%4>=2 and m in ('Ask','Shuffle'):
                source=int(ids[0])
                if m=='Shuffle':source=int(settings(int(a['seed']),n)['shuffle'][t//2,source])
                offered=get(m+'links')[t,source,:2].tolist()
                accepted=bool(get(m+'accept')[t-t%2,i])
                valid=[v for v in offered if v not in [i,*ids[:2]]]
                assert bool(valid)==accepted and (not valid or valid[0]==ids[2])
                info.update(source=source,offered=offered,accepted=accepted)
            variants.append(info)
        rows.append(dict(t=t,i=i,site=int(pos[t,i]),x=raw[t,i,Q:Q+4].tolist(),y=float(y[t,i]),
                         local=float(get('local')[t,i]),variants=variants))
    return rows


if __name__=='__main__':
    records={}
    for c in CASES:
        records[c]={}
        for s in SEEDS:
            a=load(s,c)
            records[c][s]={n:examples(a,n) for n in SIZES}
    (BASE/'examples.json').write_text(json.dumps(records,allow_nan=False,separators=(',',':')))
