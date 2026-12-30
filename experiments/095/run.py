import numpy as np
from pathlib import Path
import ctypes as ct
import sys,time
BASE=Path(__file__).resolve().parent
D=(2,4,8)
NAMES=['Return','Near','Sealed','Fixed','Positive','Shift','Private','Direct','Wired']
TASKS=['Copy','Compose']
B=384
T=B*64
V=8192
def config(k,d):
    rng=np.random.default_rng([89500+k,d])
    n=4*(d+1)
    offset=rng.integers(n)
    # Put an endpoint at address 0 for logging via circular relabeling of the entire world.
    order=(np.arange(n)+offset)%n
    data=rng.choice(np.array([-1,1],'b'),(T+d+1,n))[:,order].copy()
    tie=rng.choice(np.array([-1,1],'b'),(n,4))[order].copy()
    signs=rng.choice(np.array([-1,1],'b'),4)
    noise=np.where(rng.random((T,4))<.1,-1,1).astype('b')
    select=rng.integers(2,size=(4,d),dtype='b')
    select[:,[0,-1]]=1
    return data,tie,signs,noise,select,int(offset)
def world(k,d,o):
    data,tie,signs,noise,select,offset=config(k,d)
    n=4*(d+1)
    x=data[d:].copy()
    ends=np.arange(0,n,d+1)
    rule=np.zeros((B,n),dtype='b')
    rule[:,ends]=3
    for j in range(d):
        pos=(ends-d+j)%n
        values=data[j:T+j,pos]
        if j==0:
            target=values*noise*signs
            continue
        include=((np.arange(B)//128+o)%2)[:,None]*select[:,j]
        rule[:,pos]=1+include
        target*=np.where(np.repeat(include,64,axis=0),values,1).astype('b')
    if o<2:x[1:,ends]=target
    history=np.vstack((data[:d],x))
    shortcut=np.roll(history[:T],d,axis=1)
    return x,tie,shortcut,rule
def compute(inputs,m,debug=False,blocks=B):
    x,tie,shortcut,rule=inputs
    n=x.shape[1]
    loss=np.empty((blocks,n));code=np.empty((blocks,n),'b')
    ex=np.empty((blocks*64,3))
    state=np.empty((blocks,n,4,2)) if debug else None
    f=ct.CDLL(str(BASE/'ring.so')).ring
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*8
    f.restype=None
    a=(x,tie,shortcut if m==7 else None,rule if m==8 else None,loss,code,ex,state)
    assert all(v is None or v.flags.c_contiguous for v in a)
    f(n,blocks,m,*(None if v is None else v.ctypes.data for v in a))
    return loss,code,ex,state
def path(k,d):return BASE/'runs'/f'{k:02d}-{d}.npz'
def load(k,d):
    with np.load(path(k,d)) as a:return dict(a)
def samples(ex,x):
    times=[]
    for j in range(3):
        l=j*V
        err=(ex[:,l:l+V,0]-x[None,l+1:l+V+1,0])**2
        times+=list(l+np.array([0,63,127,2047,6143,8191,np.argmax(err[0]-err[-1])]))
    return np.array(times)
def job(k,d):
    start=time.monotonic()
    z={}
    for o in range(3):
        inputs=world(k,d,o)
        x=inputs[0]
        out=[compute(inputs,m) for m in (range(9) if o<2 else (0,6))]
        loss,code,ex=[np.stack(v) for v in list(zip(*out))[:3]]
        assert np.isfinite(loss).all() and np.isfinite(ex).all()
        t=samples(ex,x)
        z.update({f'loss{o}':loss.astype('f'),f'code{o}':code,f't{o}':t,
                  f'ex{o}':ex[:,t].astype('f'),f'obs{o}':x[t],f'y{o}':x[t+1,0]})
    data,tie,signs,noise,select,offset=config(k,d)
    np.savez_compressed(path(k,d),**z,tie=tie,signs=signs,select=select,offset=offset)
    print(k,d,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i//3,D[i%3])
