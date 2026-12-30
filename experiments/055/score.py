import json
from run import *

PERIODS=dict(original=(G-256,G),adapt=(J-256,J),first=(J,J+1),early=(J,J+128),
             later=(J+128,R),hidden=(J,R),reveal=(R,R+128),late=(L-128,L),back=(L,D),life=(0,D))
CONTRASTS=[(p,0) for p in range(1,8)]+[(p,q) for q in [1,5] for p in [4,6]]
BOOT=np.random.default_rng(855).integers(20,size=(20000,20))
WEIGHTS=np.stack([(BOOT==k).sum(1) for k in range(20)],1)/20


def desc(x):
    assert x.shape==(20,) and np.isfinite(x).all()
    lo,hi=np.percentile(WEIGHTS@x,[2.5,97.5])
    return [float(x.mean()),float(lo),float(hi),int((x>0).sum()),float(np.median(x)),
            float(x.min()),int(SEEDS[x.argmin()])]


def feedback(s,c,r):
    with np.load(BASE/'runs'/f'{s}-{c}-{r}-fast.npz') as f:return dict(f)


def error(y,g):return ((y.astype(float)-g[:,None])**2).mean(2)


def metrics(s,c,r):
    a=load(s,c,r)
    f=feedback(s,c,r)
    goal=.7*a['goal']
    loss=error(a['out'],goal)
    local=error(a['level'],goal)
    forecast=error(a['factual'],a['out'][:,8].astype(float))
    rows={}
    for k,(i,j) in PERIODS.items():
        rows[k]=dict(cost=loss[i:j].mean(0),local=local[i:j].mean(0),forecast=forecast[i:j].mean(0))
    rows['probe']=dict(cost=error(a['jointOut'][0],SIGNS).mean(0),local=error(a['soloOut'][0],SIGNS).mean(0))
    rows['returnProbe']=dict(local=error(a['soloOut'][1],SIGNS).mean(0))
    def coverage(name,w,t):
        addr=a[name][t//32].astype(int)-N
        correct=(addr>=0)&(addr<N)&(w[np.arange(N)[:,None],addr.clip(0,N-1)]!=0)
        return correct.sum()/(2*N)
    fast,final=f['loss'].sum(0)/(D*8*N)
    misc=dict(fast=fast,corrected=final,feedback=1-final/fast,
              lowerBefore=coverage('lower',a['W'],G),lowerNew=coverage('lower',a['V'],G),
              lower=coverage('lower',a['V'],J),upper=coverage('open',a['H'],J),
              relay=coverage('relay',a['H'],J),shortcuts=(a['open'][J//32]>=2*N).mean(),
              activeShortcuts=((a['open'][J//32]>=2*N)&(a['openJ'][J//32]!=0)).mean())
    return rows,misc,loss.reshape(-1,128,len(METHODS)).mean(1)


def score(c,r):
    records,misc,curve=zip(*(metrics(s,c,r) for s in SEEDS))
    result={}
    for k in records[0]:
        d=result[k]={}
        for field in records[0][k]:
            values=np.stack([row[k][field] for row in records])
            labels=LOCAL if field=='local' else METHODS
            d[field]={name:desc(x) for name,x in zip(labels,values.T)}
            if field=='forecast':continue
            d[field+'Raw']=values.tolist()
            pairs=CONTRASTS if field=='cost' else [(j,0) for j in range(1,4)]
            d[field+'Diff']={labels[p]+'-'+labels[q]:desc(values[:,p]-values[:,q]) for p,q in pairs}
    result['extra']={k:desc(np.array([u[k] for u in misc])) for k in misc[0]}
    result['curve']=np.mean(curve,axis=0).T.tolist()
    return result


if __name__=='__main__':
    data={}
    for c in CASES:
        for r in REGIMES:
            d=data[c+r]=score(c,r)
            print(c,r)
            for k in ['probe','first','hidden','reveal','late']:
                print(k,'cost',np.round([x[0] for x in d[k]['cost'].values()],4))
                if k in ['probe','hidden']:
                    for m,v in d[k]['costDiff'].items():print(m,*(round(x,4) for x in v[:3]),v[3])
            print('local',[(k,[round(x[1],4) for x in d[k]['localDiff'].values()]) for k in ['probe','returnProbe']])
            print('extras',[(k,round(v[0],5)) for k,v in d['extra'].items()])
        diff=data[c+'Interaction']={}
        for k in PERIODS.keys()|{'probe'}:
            def gap(r):
                z=np.array(data[c+r][k]['costRaw'])
                return z[:,4]-z[:,0]
            diff[k]=desc(gap('Changed')-gap('Stable'))
        print('interaction',diff['probe'],diff['hidden'])
    (BASE/'summary.json').write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=1)+'\n')
