"""Twelve private predictors. Probe outputs never enter the update."""
from pathlib import Path
import ctypes,sys
import numpy as np
BASE=Path(__file__).resolve().parent
SEEDS=range(83300,83320)
WORLDS=['Common','Separate']
METHODS=['Shared','Old','Stale','Fixed','Direct','Relay','Fast','Known','Local','Zero']
N=12288
SRC=np.array([0,1,1,2,0,2,0,2,0,2])
DST=np.array([1,0,2,1,2,0,2,0,2,0])
TICKS=np.r_[3072:5120,8192:N]
DIRS=['A→B','B→A','B→C','C→B','A→C','C→A']
def circle(angle):
    return np.stack([np.cos(angle),np.sin(angle)],axis=-1)


def world(seed,name):
    rng=np.random.default_rng([seed,33])
    phase=rng.uniform(0,2*np.pi,6)
    period=rng.uniform(7,23,6)
    x=np.empty((N,12,2))
    x[:,:6]=circle(phase+(2*np.pi/period+rng.normal(0,.08,(N,6))).cumsum(0))
    x[:,6:]=np.array([[1,0],[0,1],[-1,0],[0,-1]])[rng.integers(4,size=(N,6))]
    b=.45*circle(rng.uniform(0,2*np.pi,12))
    v=.9*circle(rng.uniform(0,2*np.pi,12))
    sign=np.where(rng.random((N,12))<.12,-1,1).cumprod(0)*rng.choice([-1,1],12)
    if name=='Common':sign[:,1:]=sign[:,:1]
    noise=rng.normal(0,.06,(N,12))
    local=(x*b).sum(2)+noise
    effect=(x*v).sum(2)*sign
    schedule=np.concatenate([rng.permutation(np.arange(32)%(2 if i<128 else 4)) for i in range(N//32)]).astype('i')
    return dict(seed=seed,name=name,x=x,b=b,v=v,sign=sign.astype('b'),noise=noise,y=local+effect,
                inverted=local-effect,init=rng.normal(0,.25,(12,2)),schedule=schedule)


def predict(x,y,inverted,init,v,schedule,**unused):
    f=ctypes.CDLL(str(BASE/'modulation.so')).modulation_run
    f.argtypes=[ctypes.c_void_p]*10
    f.restype=None
    q=2048*6+4096*10
    a=dict(train=np.empty((N,10,4),'f'),pred=np.empty((q,10,4),'f'),
           codes=np.empty((q,4),'f'),state=np.empty((13,352)))
    arrays=[x,y,inverted,init,v,schedule,*a.values()]
    assert all(z.flags.c_contiguous and z.dtype==np.float64 for z in arrays[:5])
    assert x.shape==(N,12,2) and y.shape==inverted.shape==(N,12) and init.shape==v.shape==(12,2)
    assert schedule.dtype==np.int32 and schedule.shape==(N,) and schedule.flags.c_contiguous
    assert schedule.min()>=0 and schedule.max()<=3
    f(*[z.ctypes.data for z in arrays])
    return a


def load(seed,name):
    with np.load(BASE/'runs'/f'{seed}_{name}.npz') as f:return dict(f)


def probes(a,k='pred'):
    v=a[k]
    return v[:12288].reshape(2048,6,*v.shape[1:]),v[12288:].reshape(4096,10,*v.shape[1:])


if __name__=='__main__':
    for seed in SEEDS:
        for name in WORLDS:
            a=world(seed,name)
            np.savez_compressed(BASE/'runs'/f'{seed}_{name}.npz',**a,**predict(**a))
        print(seed,flush=True)
