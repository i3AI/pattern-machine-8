"""Independent time windows, costs and paired score summaries."""
from run import *
import json

data=json.loads((BASE/'summary.json').read_text())
index=np.random.default_rng(856).integers(0,20,(20000,20))
weights=np.stack([np.bincount(i,minlength=20) for i in index])
phases=dict(initial=(1280,1536),life=(0,4096),hidden=(1536,3584),reveal=(3584,3840))
phases['return']=(3840,4096)
for i,name in enumerate('Bearly Blate Cearly Clate Dearly Dlate Eearly Elate'.split()):
    phases[name]=(1536+i*256,1792+i*256)


def check(x,y):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
def stats(x):
    lo,hi=np.quantile((weights@x)/20,[.025,.975])
    return [x.mean(),lo,hi,sum(x>0),np.median(x),min(x),85600+int(x.argmin())]


def recompute(s,c,r):
    a=load(s,c,r)
    with np.load(BASE/'runs'/f'{s}-{c}-{r}-audit.npz') as f:
        loss,mse=f['loss'],f['mse']
    signs=np.array([[.7 if not i&(1<<j) else -.7 for j in range(6)] for i in range(64)])
    def costs(x,g):return np.stack([((col.astype(float)-g)**2).sum(1)/6 for col in x.swapaxes(0,1)],1)
    cost=costs(a['out'],.7*a['goal'])
    rows={'probe':dict(cost=costs(a['probeOut'][0],signs).mean(0))}
    for k,(i,j) in phases.items():
        u,v=loss[i:j].sum(0)/(j-i)
        rows[k]=dict(cost=cost[i:j].mean(0),forecast=mse[i:j].mean(0),fast=[u,v,(u-v)/u])
    return rows,cost.reshape(32,128,10).mean(1)


assert len(list((BASE/'runs').glob('*.npz')))==160
for c in CASES:
    pairs={}
    for r in REGIMES:
        rows,curves=zip(*(recompute(s,c,r) for s in SEEDS))
        d=data[c+r]
        check(np.mean(curves,0).T,d['curve'])
        for p in rows[0]:
            for k in rows[0][p]:
                mat=np.stack([a[p][k] for a in rows])
                labels=['Fast','Corrected','savings'] if k=='fast' else METHODS
                for m,x in zip(labels,mat.T):check(stats(x),d[p][k][m])
                if k!='cost':continue
                check(mat,d[p]['raw'])
                for label,value in d[p]['diff'].items():
                    i,j=map(METHODS.index,label.split('-'))
                    check(stats(mat[:,i]-mat[:,j]),value)
                gap=mat[:,7]-mat[:,0]
                if r=='Same':pairs[p]=gap
                else:check(stats(gap-pairs[p]),data[c+'Interaction'][p])
        print(c,r,'all summaries verified')
