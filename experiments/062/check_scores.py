import json
from run import *
from release import dest
from numpy.testing import assert_allclose as check
data=json.loads((BASE/'summary.json').read_text())
extra=json.loads((BASE/'release.json').read_text())
idx=np.random.default_rng(862).choice(16,size=(20000,16))
def confirm(x,row):
    lo,hi=np.quantile(x[idx].mean(1),[.025,.975])
    check([np.mean(x),lo,hi,sum(x>0),np.median(x),min(x),86200+np.argmin(x)],row,atol=1e-11)
for N in WIDTHS:
    for c in CASES:
        raw=[load(seed,N,c) for seed in SEEDS]
        released=[]
        for s in SEEDS:
            with np.load(dest(s,N,c)) as a:released.append(dict(a))
        z=data[c+str(N)]
        phases=dict(Before=slice(1024,1536),All=slice(1536,None),Changed=slice(2816,None),
                   Early=np.r_[1536:1664,2176:2304,2816:2944],Late=slice(-640,None))
        for p,j in phases.items():
            confirm(np.array([r['sourceCost'][:,j].mean() for r in raw]),z['source'][p])
        for m in METRICS:
            tab=z[m]
            a=np.stack([r[m] for r in raw])
            x=np.stack([r[m] for r in released])
            other=extra[c+str(N)][m]
            check(np.array(tab['curve']).T,[v.mean((0,1)) for v in np.split(a,32,axis=1)])
            check(other['curve'],[v.mean() for v in np.split(x,32,axis=1)])
            for p,j in phases.items():
                row=tab[p]
                v=a[:,j].mean(1)
                check(row['raw'],v)
                check([row['mean'][n] for n in NAMES],v.mean(0))
                for key,val in row['diff'].items():
                    k,l=map(NAMES.index,key.split('-'))
                    confirm(v[:,k]-v[:,l],val)
                vals=x[:,j].mean(1)
                check(vals,other[p]['raw']);check(vals.mean(),other[p]['mean'])
                confirm(vals-a[:,:,0].copy()[:,j].mean(1),other[p]['diff'])
        print(N,c,'all scores checked')
