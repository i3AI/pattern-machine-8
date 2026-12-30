"""Unsegmented input. Labels are kept out of the native predictor."""
import ctypes
import sys
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
SEEDS=range(83000,83020)
WORLDS=['Waves','Store','Noise']
METHODS=['Local','Error','Reading','Same','Late','Flat','Old error','Old reading','Copy','Zero']
B=8192
N=3*B


def world(seed,name):
    rng=np.random.default_rng([seed,30,WORLDS.index(name)])
    change=np.arange(N)//B==1
    release=np.zeros(N,bool)
    if name=='Waves':
        p,q=rng.uniform(0,2*np.pi,2)
        P,Q=rng.uniform(13,19),rng.uniform(41,63)
        u=p+np.r_[0,(2*np.pi/np.where(change,.58*P,P)+rng.normal(0,.012,N)).cumsum()]
        v=q+np.r_[0,(2*np.pi/np.where(change,.72*Q,Q)).cumsum()]
        clean=.68*np.sin(u+.7*np.sin(v))+.28*np.sin(v)
        x=clean+rng.normal(0,.055,N+1)
        params=[p,q,P,Q]
    elif name=='Store':
        level,threshold,r=rng.random(),rng.uniform(.88,1.12),rng.uniform(.032,.046)
        params=[level,threshold,r]
        amount=np.maximum(0,rng.normal(np.where(change,1.7*r,r),.004))
        charge=np.empty(N+1)
        charge[0]=level
        for i,step in enumerate(amount):
            level+=step
            if level>=threshold:
                level-=threshold
                threshold=rng.uniform(.88,1.12)
                release[i]=True
            charge[i+1]=level
        clean=1.7*charge-.85
        x=clean+rng.normal(0,.025,N+1)
    else:
        params=[]
        x=rng.uniform(-1,1,N+1)
        clean=x.copy()
    return dict(seed=seed,name=name,x=x,release=release,clean=clean,params=np.asarray(params))


def predict(x,when=B):
    lib=ctypes.CDLL(str(BASE/'continuous.so'))
    func=lib.stream
    func.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*3
    func.restype=None
    n=len(x)-1
    assert x.ndim==1 and 0<when<n and x.flags.c_contiguous and x.dtype==np.float64
    y=np.empty((n,len(METHODS)))
    w=np.empty((2,2,45))
    func(n,when,x.ctypes.data,y.ctypes.data,w.ctypes.data)
    return dict(pred=y,weights=w)


def path(seed,name):
    return BASE/'runs'/f'{seed}_{name}.npz'


def load(seed,name):
    with np.load(path(seed,name)) as f:
        return dict(f)


if __name__=='__main__':
    for seed in SEEDS:
        for name in WORLDS:
            a=world(seed,name)
            np.savez_compressed(path(seed,name),**a,**predict(a['x']))
