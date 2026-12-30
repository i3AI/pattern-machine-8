from run import *
import json

PHASES={'Before':(1536,G),'Early':(G,G+256),'Hidden':(G,D),'Late':(3072,D)}
METRICS=['forecast','cost']
idx=np.random.default_rng(859).integers(20,size=(20000,20))
weight=np.eye(20)[idx].mean(1)


def stat(x):
    return [x.mean(),*np.percentile(weight@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]


def score(d,c):
    data={}
    paired={}
    for r in REGIMES:
        rows=[load(seed,d,c,r) for seed in SEEDS]
        for q,role in enumerate(ROLES):
            for m in METRICS:
                a=np.stack([rec[m][q,:,:9 if m=='forecast' else K] for rec in rows])
                names=NAMES[:a.shape[2]]
                tab=data.setdefault(role+m,{})
                curr=tab[r]=dict(curve=a.mean(0).reshape(32,128,-1).mean(1).T.tolist())
                for p,(lo,hi) in PHASES.items():
                    v=a[:,lo:hi].mean(1)
                    change=v[:,6]-v[:,0]
                    if r=='Same':paired[role,m,p]=change
                    else:tab[p]=stat(change-paired[role,m,p])
                    curr[p]=dict(raw=v.tolist(),mean=dict(zip(names,v.mean(0))),
                                 diff={k:stat(v[:,j]-v[:,0]) for j,k in enumerate(names) if j})
        del rows
    return data


if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==160
    data={c+str(d):score(d,c) for d in WIDTHS for c in CASES}
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False,indent=1)+'\n')
    for k,row in data.items():
        for role in ROLES:
            for m in METRICS:
                q=row[role+m]['Change']['Late']
                print(k,role,m,' '.join(f'{i} {v:.5f}' for i,v in q['mean'].items()))
                print('lower limit <=0:',[i for i,v in q['diff'].items() if v[1]<=0])
