import sys,hashlib
from pathlib import Path
import numpy as np
from pm8.echo import METHODS,train,project
BASE=Path(__file__).resolve().parent
T=12288
SEEDS=range(88200,88212)
DOM=['Flow','Votes']
def job(i):return SEEDS[i%12],[16,64][i//12]
def path(s,n):return BASE/'runs'/f'{s}-{n}.npz'
def read(*args):
    with np.load(path(*args)) as f:return dict(f)
def setup(s,n):
    g=np.random.default_rng([s,n,82])
    p=g.permuted(np.tile(np.arange(4,dtype=np.int8),(2,n,1)),axis=-1)
    order=g.permuted(np.tile(np.arange(n),(2,1)),axis=1)
    steps=(g.random((T+16,n//4))<1/128)*g.integers(1,4,(T+16,n//4))
    steps[0]=g.integers(4,size=n//4)
    drive=(steps.cumsum(0)%4).astype(np.int8)
    onset=g.random((T,2,n))<1/512
    noise=np.stack([g.normal(0,.55,(T,n)),g.random((T,n))],1)
    init=np.stack([g.normal(size=n),g.choice([-1.,1.],n)])
    trial=g.random((T//128,2*n,n)).argsort(-1)[:,:,:4]+(np.arange(2*n)<n)[None,:,None]*n
    return dict(perm=p,group=order//4,lag=(order%4>=2)*16,drive=drive,onset=onset,noise=noise,init=init,trials=trial.astype(np.int16))
def world(r):
    n=len(r['init'][0])
    t=np.arange(T)[:,None,None]
    g=(r['group']+((t>=4096)&(t<8192))*np.array([0,1])[:,None])%(n//4)
    base=r['drive'][t+16-r['lag'],g]
    private=t-np.maximum.accumulate(np.where(r['onset'],t,-32),axis=0)<32
    law=r['perm'][np.arange(2)[:,None],np.arange(n),(base+private)%4]
    return g,base,private,law
def ally(r,g):
    n=g.shape[2]
    q=np.empty((T//8,2,n),np.int16)
    for d in range(2):
        other=g[::8,1-d]
        for j in (0,512,1024):
            mapping=[np.flatnonzero((other[j]==u)&(r['lag'][1-d]==0))[0] for u in range(n//4)]
            q[j:j+512,d]=np.array(mapping)[g[8*j,d]]+(1-d)*n
    return q.reshape(len(q),-1)
def simulate(r,law):
    n=law.shape[-1];x=np.empty((T+1,2,n));x[0]=r['init']
    src=(np.arange(n)+2*(law%2)-1)%n
    sign=1-2*(law//2)
    for i,(j,k) in enumerate(zip(src,sign)):
        v=x[i,np.arange(2)[:,None],j]*k
        x[i+1,0]=.72*v[0]+.18*x[i,0]+r['noise'][i,0]
        u=r['noise'][i,1]
        x[i+1,1]=np.select([u<.7,u<.86,u<.93],[v[1],x[i,1],-1.],1.)
    return x
def play(r):
    l=world(r)[3]
    w=np.array([[1,0,0],[0,0,1],[-1,0,0],[0,0,-1]])[l]*np.array([.72,.7])[:,None,None]
    w[...,1]=np.array([.18,.16])[:,None]
    return project(r,w)
def digest(p):return np.frombuffer(hashlib.sha256(p.tobytes()).digest(),np.uint8)
def record(s,n):
    r=setup(s,n);g,b,m,l=world(r)
    r['x']=simulate(r,l)
    r.update(train(r['x'],r['trials'],ally(r,g)))
    p=play(r)
    assert np.isfinite(p).all()
    r['digest']=digest(p)
    np.savez_compressed(path(s,n),**r)
    print(s,n,flush=True)
if __name__=='__main__':record(*job(int(sys.argv[1])))
