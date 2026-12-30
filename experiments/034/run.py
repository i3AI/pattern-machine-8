import importlib.util
from pathlib import Path
import numpy as np
from pm8.affiliation import Population,infer,sensitivity,dot

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prior',BASE.parent/'033'/'run.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
SEEDS=range(83400,83420)
CASES=['World','Sensor']
METHODS=['Two','Old','Late','Sketch','Grouped','Local','Global','Relay','Swap']
N=12288
F=8192
R=10240
SRC=np.array([0,1,1,2])
DST=np.array([1,0,2,1])


def world(seed,case):
    a=prior.world(seed,'Common')
    rng=np.random.default_rng([seed,34])
    schedule=np.concatenate([rng.permutation(np.arange(32)%4) for _ in range(N//32)]).astype('i')
    j=F+np.flatnonzero(schedule[F:]==1)[0]
    schedule[F],schedule[j]=schedule[j],schedule[F]
    z=np.where(rng.random((N,2))<.12,-1,1).cumprod(0)*rng.choice([-1,1],2)
    z[:F]*=z[F-1]*[1,-1]
    z[F]=[-1 if case=='World' else 1,-1]
    z[F+1:]*=z[F+1]*[1,-1]
    group=np.r_[0,rng.permutation([0,1,1]),rng.permutation([0,0,1,1]),rng.permutation([0,0,1,1])]
    labels=np.zeros((N,12),'b')
    labels[4096:R]=group
    if case=='Sensor':labels[F:R,0]=1
    signs=z[np.arange(N)[:,None],labels]
    w=np.stack([a['init'],rng.normal(0,.25,(12,2))],axis=1)
    y=(a['b']*a['x']).sum(2)+a['noise']+signs*(a['v']*a['x']).sum(2)
    return dict(seed=seed,case=case,x=a['x'],noise=a['noise'],b=a['b'],v=a['v'],y=y,
                labels=labels,z=z.astype('b'),init=w,schedule=schedule)


def reference(a):
    # The two comparisons are the exact implementation of 033.
    import ctypes
    f=ctypes.CDLL(str(BASE/'reference.so')).compare34
    f.argtypes=[ctypes.c_void_p]*6
    f.restype=None
    out=np.empty((N,3,2,4),'f')
    state=np.empty((13,352))
    arrays=[a['x'],a['y'],a['init'][:,0].copy(),a['schedule'],out,state]
    assert all(z.flags.c_contiguous for z in arrays)
    assert all(z.dtype==np.float64 for z in arrays[:3])
    assert [z.shape for z in arrays[:4]]==[(N,12,2),(N,12),(12,2),(N,)]
    assert arrays[3].dtype==np.int32 and arrays[3].min()>=0 and arrays[3].max()<=3
    f(*[z.ctypes.data for z in arrays])
    return out[:,[2,0,1]],state


def simulate(records):
    assert [(int(a['seed']),str(a['case'])) for a in records]==[(int(a['seed']),c) for a in records[::2] for c in CASES]
    n=len(records)
    i=np.arange(n)
    def stack(k):return np.stack([a[k] for a in records])
    x=stack('x').reshape(n,N,3,4,2)
    y=stack('y').reshape(n,N,3,4)
    labels=stack('labels').reshape(n,N,3,4)
    schedule=stack('schedule')
    net=Population(stack('init').reshape(n,3,4,2,2))
    state=np.empty((n,13,144))
    pred=np.full((n,N,3,9,4),np.nan,'f')  # columns 6 and 7 are filled by reference()
    code=np.empty((n,N,3,2),'f')
    last=np.zeros((n,3,2))
    for t in range(N):
        if t%1024==0:state[:,t//1024]=net.snapshot()
        if t==4096:net.capture()
        d=schedule[:,t]
        src=np.column_stack([SRC[d],np.zeros(n,int),np.full(n,2)])
        dst=np.column_stack([DST[d],np.full(n,2),np.zeros(n,int)])
        f=x[:,t]
        obs=y[:,t]
        if t==F:
            r=obs[:,0,:1]-dot(net.base[:,0,:1],f[:,0,:1])
            h=sensitivity(net.w[:,0,:1],f[:,0,:1])
            isolated=dot(net.base[:,2],f[:,2])+dot(sensitivity(net.w[:,2],f[:,2]),infer(h,r)[:,None])
        s,mix=net.codes(f,obs)
        p,coeff=net.predict(f,obs,src,dst,s,mix,last,labels[:,t])
        code[:,t]=s
        pred[:,t,:,:6]=p
        # Counterfactual readout. Twin weights are never inputs to learn().
        swap=p[:,:,0].copy()
        alt=sensitivity(net.w[i^1,0,0],f[:,0,0])
        swap[:,:,0]=np.where(dst==0,p[:,:,5,0]+dot(alt[:,None],s[i[:,None],src]),swap[:,:,0])
        pred[:,t,:,8]=swap
        net.learn(f,obs,src[:,0],dst[:,0],p[:,0],s,mix,coeff)
        last=s
    state[:,-1]=net.snapshot()
    return dict(state=state,pred=pred,code=code,isolated=isolated)


def load(seed,case):
    with np.load(BASE/'runs'/f'{seed}_{case}.npz') as f:return dict(f)


if __name__=='__main__':
    records=[world(s,c) for s in SEEDS for c in CASES]
    result=simulate(records)
    for j,a in enumerate(records):
        b={k:v[j] for k,v in result.items()}
        refs,b['reference']=reference(a)
        b['pred'][:,:,6:8]=refs
        np.savez_compressed(BASE/'runs'/f"{a['seed']}_{a['case']}.npz",**a,**b)
        print(j,flush=True)
