"""Re-score the recorded branches and reconstruct all paired intervals."""
from run import *
import json

draws=np.random.default_rng(854).integers(0,20,size=(20000,20))
counts=np.zeros((20000,20))
for i,x in enumerate(draws):
    counts[i]=np.bincount(x,minlength=20)
def check(x,y):np.testing.assert_allclose(x,y,atol=1e-11,rtol=1e-11)
def stats(x):
    lo,hi=np.quantile((counts@x)/20,[.025,.975])
    return [np.mean(x),lo,hi,sum(x>0),np.median(x),min(x),85400+int(x.argmin())]

def recompute(s,c,n):
    a=load(s,c,n)
    with np.load(BASE/'runs'/f'{s}-{c}-{n}-feedback.npz') as f:
        y=f['loss']
        assert f['ties']==0 and f['maximum']==0
    r={}
    truth=(a['W']!=0)
    links=np.stack([np.isin(a['link'][:,j],np.flatnonzero(row)+n).sum(1) for j,row in enumerate(truth)])
    cov=links.mean(0)/2
    m=a['mask']
    e=(a['mean'].astype(float)-.7*a['goal'][:,None,:])**2
    timeline=np.einsum('tmn,tn->tm',e,m/m.sum(1,keepdims=True))
    for k,lo,hi in [('solo',0,3072),('lateSolo',2816,3072),('first',3072,3073),('jointRun',3072,3584),
                    ('firstBack',3584,3585),('back',3584,4096),('life',0,4096)]:
        r[k]=(timeline[lo:hi].mean(0),a['act'][lo:hi])
    i=np.arange(2*n)
    for k in ['before','after']:
        actual=a[k+'_mean'][i,:,i%n].astype(float)
        r[k]=(((actual-np.where(i[:,None]<n,.7,-.7))**2).mean(0),a[k+'_act'])
    conflict=np.zeros_like(a['probes'],bool)
    for j in range(n):
        p,q=np.flatnonzero(truth[:,j])
        contested=(a['probes'][:,p]*a['W'][p,j]*a['probes'][:,q]*a['W'][q,j]<0)
        conflict[:,p]|=contested
        conflict[:,q]|=contested
    z=(a['joint_mean'].transpose(0,2,1).astype(float)-a['probes'][:,:,None]*.7)**2
    for k,sl in [('joint',np.ones_like(conflict)),('clear',~conflict),('conflict',conflict)]:
        r[k]=(z[sl].mean(0),a['joint_act'])
    f,h=y.mean(0)/(n*8)
    extra=dict(fast=f,corrected=h,feedback=(f-h)/f,coverage=cov[96],returnCoverage=cov[112],
               jointCoverage=cov[96:112].mean(),conflict=conflict.sum()/conflict.size,explore=sum(a['explore'].tolist())/D)
    return r,extra,timeline

summary=json.loads((BASE/'summary.json').read_text())
assert len(list((BASE/'runs').glob('*.npz')))==160
for c in CASES:
    for n in SIZES:
        d=summary[c+str(n)]
        rows,extra,paths=zip(*(recompute(s,c,n) for s in SEEDS))
        check(np.mean(paths,axis=0).reshape(32,128,7).mean(1).T,d['curve'])
        for k in extra[0]:check(stats(np.array([x[k] for x in extra])),d['extra'][k])
        for k in rows[0]:
            cost=np.stack([r[k][0] for r in rows])
            moves=np.stack([abs(r[k][1]).sum(2).mean(0) for r in rows])
            check(cost,d[k]['raw'])
            for i,m in enumerate(METHODS):
                for key,values in [('cost',cost),('motors',moves),('advantage',cost-cost[:,0:1])]:
                    check(stats(values[:,i]),d[k][key][m])
        print(c,n,'all scores checked')
