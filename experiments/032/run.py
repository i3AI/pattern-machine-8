"""Expose one endpoint and a single bridge. Other views are evaluation-only."""
from pathlib import Path
from itertools import product
import ctypes,sys,importlib.util
import numpy as np

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('streams',BASE.parent/'030'/'run.py')
streams=importlib.util.module_from_spec(spec)
spec.loader.exec_module(streams)
B,N=streams.B,streams.N
SEEDS=range(83200,83220)
WORLDS=['Waves','Store']
CASES=['Connected','Independent','Permuted']
CELLS=list(product(WORLDS,CASES))
METHODS=['Check','Echo','Link','Force','Average','Direct','Gate direct','Old','Locked','Known','Cut']
M=len(METHODS)
WINDOWS={'All':(0,N),'Initial':(B-2048,B),'Change':(B,B+128),
         'Fast':(2*B-2048,2*B),'Return':(2*B,2*B+128),'Final':(N-2048,N)}


def signals(seed,w):
    return np.column_stack([1.35*streams.world(10*seed+i,w)['clean'][1:] for i in range(4)])


def world(seed,w,case,clean=None):
    if clean is None:clean=signals(seed,w)
    rng=np.random.default_rng([seed,32,WORLDS.index(w)])
    ports=rng.permutation(4)
    design=np.concatenate([rng.permutation(8) for _ in range(N//8)])
    side,k=design//4,design%4
    probe=rng.integers(0,4,N)
    mix=[]
    for _ in range(6):
        q,r=np.linalg.qr(rng.standard_normal((3,3)))
        mix.append(q*np.sign(r.diagonal()))
    mix=np.stack(mix)
    order=np.arange(N)
    if case=='Permuted':
        sampler=np.random.default_rng([seed,320,WORLDS.index(w)])
        order=np.concatenate([sampler.permutation(B)+j for j in range(0,N,B)])
    s,d,p,q=clean[order].T
    t=d if case=='Independent' else s
    fast=(np.arange(N)//B==1).astype(int)
    role=ports[k].copy()
    role=np.where((role<2)&(fast==1),1-role,role)
    known=ports.argsort()[fast] if case!='Independent' else np.full(N,-1)
    u=np.empty((N,6,3))
    u[:,:,2]=rng.normal(0,.24,(N,6))[order]
    u[:,0,:2]=np.stack([s,p],axis=1)
    u[:,1,:2]=np.stack([t,q],axis=1)
    u[:,2:,1]=rng.normal(0,.68,(N,4))[order]
    for j,r in enumerate(ports):
        if r<2:
            u[:,j+2,0]=np.where(side==0,s,np.where(fast==r,t,-t))
        elif r==2:
            u[:,j+2,:2]=np.stack([p,q],axis=1)
        else:
            u[:,j+2,0]=np.where(side==0,p,q)
    analog=np.einsum('tik,ijk->tij',u,mix)+rng.normal(0,.035,u.shape)[order]
    digit=np.rint(analog/.3).clip(-7,7).astype(np.int8)
    idx=np.arange(N)
    samples=np.stack([digit[idx,side],digit[idx,k+2]],axis=1)
    schedule=np.column_stack([side,k,probe]).astype(np.int32)
    return dict(seed=seed,world=w,case=case,samples=samples,target=digit[idx,1-side],
                ports=ports,schedule=schedule,mix=mix,known=known.astype(np.int32),order=order)


def predict(schedule,samples,known):
    f=ctypes.CDLL(str(BASE/'routes.so')).routes_run
    f.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*9
    f.restype=None
    assert schedule.dtype==known.dtype==np.int32 and schedule.shape==(N,3)
    assert samples.shape==(N,2,3) and known.shape==(N,)
    assert np.all((schedule>=0)&(schedule<[2,4,4])) and np.all((known>=-1)&(known<4))
    out=dict(pred=np.empty((N,M,3),'f'),choice=np.empty((N,5),np.int32),
             scores=np.empty((N,13),'f'),probes=np.empty((N,2,3),'f'),
             edge_loss=np.empty((N,2)),state=np.empty((N//1024+1,90)))
    arrays=[schedule,np.ascontiguousarray(samples,dtype=float)*.3,known,*out.values()]
    assert all(a.flags.c_contiguous for a in arrays)
    f(N,B,*[a.ctypes.data for a in arrays])
    return out


def execute(a):
    return {**a,**predict(a['schedule'],a['samples'],a['known'])}


def path(s,w,c):
    return BASE/'runs'/f'{s}_{w}_{c}.npz'


def load(s,w,c):
    with np.load(path(s,w,c)) as z:return dict(z)


if __name__=='__main__':
    s=int(sys.argv[1])
    for w in WORLDS:
        clean=signals(s,w)
        for c in CASES:
            np.savez_compressed(path(s,w,c),**execute(world(s,w,c,clean)))
    print(s,flush=True)
