import sys,hashlib
from pathlib import Path
import numpy as np
from pm8.mosaic import train,predict,NAMES
BASE=Path(__file__).resolve().parent
SEEDS=range(88100,88112)
T=2176
DOM=['Flow','Votes']
SCHED=['Together','Apart']
CASES=[(n,d,a) for n in (16,96) for d in range(2) for a in range(2)]
def job(j):return (SEEDS[j%12],*CASES[j//12])
def path(s,n,d,a):return BASE/'runs'/f'{s}-{n}-{d}-{a}.npz'
def read(*args):
    with np.load(path(*args)) as q:return dict(q)
def setup(s,n,d,a):
    rng=np.random.default_rng([s,n,d,81])
    perm=rng.permuted(np.tile(np.arange(4,dtype=np.int8),(n,1)),axis=1)
    edges=np.cumsum([0]+[256]*3+[96]*6+[256]+[96]*6)
    edges[1:-1]+=rng.integers(-15,16,15)
    roll=rng.random((12,n))
    modes=np.zeros((16,n),np.int8)
    modes[1]=1;modes[2]=2;modes[9]=3
    for j,k in enumerate([*range(3,9),*range(10,16)]):
        m=3 if k<9 else 4
        modes[k]=(modes[k-1]+1+(roll[j,:n if a else 1]*(m-1)).astype(int))%m
    if d==0:
        init=rng.normal(size=n)
        noise=rng.normal(0,.55,(T,n))
    else:
        init=rng.choice([-1.,1.],n)
        noise=rng.random((T,n))
    return dict(perm=perm,edges=edges,modes=modes,init=init,noise=noise)
def laws(r):
    return np.repeat(r['perm'][np.arange(len(r['perm'])),r['modes']],np.diff(r['edges']),0)
def simulate(r,d):
    law=laws(r);n=len(r['init'])
    src=(np.arange(n)+np.where(law%2,1,-1))%n
    sign=np.where(law<2,1,-1)
    x=np.empty((T+1,n));x[0]=r['init']
    for t,u in enumerate(r['noise']):
        v=x[t,src[t]]*sign[t]
        if d==0:x[t+1]=.72*v+.18*x[t]+u
        else:x[t+1]=np.where(u<.7,v,np.where(u<.86,x[t],np.where(u<.93,-1.,1.)))
    return x
def play(r,d):
    law=laws(r)
    w=np.zeros((*law.shape,3))
    w[...,1]=.16 if d else .18
    np.put_along_axis(w,2*(law%2)[...,None],(np.where(law<2,1,-1)*(.70 if d else .72))[...,None],2)
    return predict(r,w)
def digest(p):return np.frombuffer(hashlib.sha256(p.tobytes()).digest(),np.uint8)
def record(s,n,d,a):
    r=setup(s,n,d,a)
    r['x']=simulate(r,d)
    r.update(train(r['x']))
    p=play(r,d)
    assert np.isfinite(p).all()
    r['digest']=digest(p)
    np.savez_compressed(path(s,n,d,a),**r)
    print(s,n,d,a,flush=True)
if __name__=='__main__':record(*job(int(sys.argv[1])))
