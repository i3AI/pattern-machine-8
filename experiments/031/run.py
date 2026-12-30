"""Synchronized observations, disjoint training pairs, isolated test queries."""
import ctypes,sys,importlib.util
from pathlib import Path
from itertools import product
import numpy as np

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('streams',BASE.parent/'030'/'run.py')
streams=importlib.util.module_from_spec(spec)
spec.loader.exec_module(streams)
B,N=streams.B,streams.N
SEEDS=range(83100,83120)
WORLDS=['Waves','Store']
GAINS=['ordinary','weak']
CELLS=list(product(WORLDS,GAINS))
METHODS=['Shared','Old','Anchor','Free','Relay','Wide','Stale','Cut']
SRC=np.array([0,2,1,0,1,2])
DST=np.array([2,0,0,1,2,1])
DIRS=['A→C','C→A','B→A','A→B','B→C','C→B']
WINDOWS={'Initial':(B-2048,B),'Join':(B,B+128),'Before return':(2*B-2048,2*B),
         'Return':(2*B,2*B+128),'Final':(N-2048,N)}
TICKS=np.concatenate([np.arange(i,j) for i,j in WINDOWS.values()])


def world(seed,name,gain):
    rng=np.random.default_rng([seed,31,WORLDS.index(name)])
    shared=1.35*np.stack([streams.world(10*seed+h,name)['clean'][1:] for h in (0,1)],axis=1)
    private=rng.normal(0,.48,(N,3))
    mix=[]
    for _ in range(3):
        q,r=np.linalg.qr(rng.standard_normal((3,3)))
        mix.append(q*np.sign(r.diagonal()))
    mix=np.stack(mix)
    u=np.empty((N,3,3))
    u[:,:,:2]=shared[:,None]
    if gain=='weak':u[:,1,:2]*=.5
    u[:,:,2]=private
    analog=np.einsum('tij,ikj->tik',u,mix)+rng.normal(0,.035,u.shape)
    x=np.clip(np.rint(analog/.3),-7,7).astype(np.int8)
    schedule=np.zeros(N,np.int32)
    for j in range(B,N,64):schedule[j:j+64]=rng.permutation(np.arange(64)%2)
    init=rng.normal(0,.2,(2,3,3,2))
    return dict(seed=seed,name=name,gain=gain,x=x,schedule=schedule,init=init,mix=mix,shared=shared)


def pairs(x,schedule):
    return x[np.arange(len(x))[:,None],schedule[:,None]+np.arange(2)]


def predict(init,schedule,train,x):
    func=ctypes.CDLL(str(BASE/'ports.so')).run_ports
    func.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*9
    func.restype=None
    slots=np.full(N,-1,np.int32)
    slots[TICKS]=np.arange(len(TICKS))
    states=np.empty((N//1024+1,132))
    pred=np.empty((len(TICKS),6,8,3),np.float32)
    loss=np.empty((N,2,8),np.float32)
    codes=np.empty((len(TICKS),3,2),np.int8)
    assert train.shape==(N,2,3) and x.shape==(N,3,3)
    assert schedule.shape==(N,) and schedule.dtype==np.int32 and np.isin(schedule,[0,1]).all()
    assert init.shape==(2,3,3,2) and init.dtype==np.float64
    arrays=[init,schedule,np.ascontiguousarray(train,dtype=float)*.3,np.ascontiguousarray(x,dtype=float)*.3,
            slots,states,pred,loss,codes]
    assert all(a.flags.c_contiguous for a in arrays)
    func(N,B,*[a.ctypes.data for a in arrays])
    return dict(states=states,pred=pred,loss=loss,codes=codes)


def execute(s,w,g):
    a=world(s,w,g)
    return {**a,**predict(a['init'],a['schedule'],pairs(a['x'],a['schedule']),a['x'])}


def path(s,w,g):
    return BASE/'runs'/f'{s}_{w}_{g}.npz'


def load(s,w,g):
    with np.load(path(s,w,g)) as f:
        return dict(f)


if __name__=='__main__':
    s=int(sys.argv[1])
    for cell in CELLS:
        np.savez_compressed(path(s,*cell),**execute(s,*cell))
    print(s,flush=True)
