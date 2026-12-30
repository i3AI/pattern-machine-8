import json
from run import *
from numpy.testing import assert_allclose as check

data=json.loads((BASE/'summary.json').read_text())
idx=np.random.default_rng(860).choice(16,size=(20000,16))
def confirm(x,row):
    lo,hi=np.quantile(x[idx].mean(1),[.025,.975])
    check([np.mean(x),lo,hi,sum(x>0),np.median(x),min(x),86000+np.argmin(x)],row,atol=1e-11)

for d in WIDTHS:
    for c in CASES:
        raw=[load(seed,d,c) for seed in SEEDS]
        for q,role in enumerate(ROLES):
            for m in METRICS:
                tab=data[c+str(d)][role+m]
                a=np.stack([r[m][q] for r in raw])
                check(np.array(tab['curve']).T,[x.mean((0,1)) for x in np.split(a,32,axis=1)])
                for p,j in dict(All=slice(None),Before=slice(2048),Hidden=slice(2048,None),
                                Early=slice(2048,2304),Late=slice(-1024,None)).items():
                    row=tab[p]
                    v=a[:,j].mean(1)
                    check(row['raw'],v)
                    check([row['mean'][n] for n in NAMES],v.mean(0))
                    for key,val in row['diff'].items():
                        k,l=map(NAMES.index,key.split('-'))
                        confirm(v[:,k]-v[:,l],val)
        print(d,c,'all summary values verified',flush=True)
