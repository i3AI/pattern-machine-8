import json
from run import *
from numpy.testing import assert_allclose as check
data=json.loads((BASE/'summary.json').read_text())
idx=np.random.default_rng(861).choice(16,size=(20000,16))
def confirm(x,row):
    lo,hi=np.quantile(x[idx].mean(1),[.025,.975])
    check([np.mean(x),lo,hi,sum(x>0),np.median(x),min(x),86100+np.argmin(x)],row,atol=1e-11)

for N in WIDTHS:
    for c in CASES:
        raw=[load(seed,N,c) for seed in SEEDS]
        data1=data[c+str(N)]
        for i,n in enumerate(['Find','Raw','Project']):
            row=data1[n]
            match=np.array([int(np.argmin(r['loss'][i])==r['true']) for r in raw])
            confirm(match-1/N,row['excess'])
            assert row['related']==match.sum() and row['foil']==sum(int(r['loss'][i].argmin()==r['foil']) for r in raw)
        for m in METRICS:
            tab=data1[m]
            a=np.stack([r[m] for r in raw])
            check(np.array(tab['curve']).T,[x.mean((0,1)) for x in np.split(a[:,3072:],16,axis=1)])
            for p,j in dict(Before=slice(3072),All=slice(3072,None),First=slice(3072,3584),Second=slice(3584,None),
                           Early=slice(3584,3712),Late=slice(-256,None)).items():
                row=tab[p]
                v=a[:,j].mean(1)
                check(row['raw'],v)
                check([row['mean'][n] for n in NAMES],v.mean(0))
                for key,val in row['diff'].items():
                    k,l=map(NAMES.index,key.split('-'))
                    confirm(v[:,k]-v[:,l],val)
        print(N,c,'verified scores and paired limits',flush=True)
