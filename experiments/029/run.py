"""Two sources of information, tested on isolated continuations of one learner."""
import ctypes,importlib.util,sys
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prior',BASE.parent/'027'/'run.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
detect,params,outputs=prior.detect,prior.params,prior.outputs
N,K,M=prior.N,prior.K,prior.M
WORLDS,ORDERS=prior.WORLDS,prior.ORDERS
CASES=('reference','driven')
SEEDS=range(82900,82920)
METHODS=['Blend','Residual','Local','Distant','Convex','Drop mean','Old','Global','Best source','Copy']
FIELDS=['slot','hit','alarm','vote','beta','a','b','w','ga','gb','L0','L1','F0','F1','keys','rows']
ROLES=('history','input','both')


def world(seed,domain,case,order):
    a=prior.world(seed,domain,'conflict',order)
    rng=np.random.default_rng([seed,29,WORLDS.index(domain)])
    rng_role=rng.permutation([0,0,0,1,1,2,2,2])
    signs=rng.choice([-1,1],8)
    dt=a['durations']
    d=a['x'].shape[1]
    if d==1:
        f=rng.choice([-3.,3.],(len(dt),1))
    else:
        angle=rng.uniform(0,2*np.pi,len(dt))
        f=3*np.column_stack([np.cos(angle),np.sin(angle)])
    if case=='reference':
        f.fill(0)
        rng_role.fill(0)
    q=a['pairs'][:,1]
    role=rng_role[q]
    lw=np.r_[0,dt.cumsum()]
    end=np.searchsorted(lw,a['stop'])
    begin=np.searchsorted(lw,a['starts'])
    fx=signs[q,None]*f[end-1]*(role[:,None]!=0)
    distant=a['answer']*(role[:,None]!=1)
    # Drive already available during the preceding hold generates the next level.
    shift=np.zeros_like(f)
    shift[end]=distant+fx-a['answer']
    x=a['x']+np.repeat(shift,dt,axis=0)
    inp=np.repeat(f,dt,axis=0)
    probes=np.r_[2*N:2*N+K,N-48:N,2*N+K:2*N+2*K,2*N-48:2*N]
    idx=np.r_[np.arange(2*N),probes]
    if case=='driven':
        idx=np.r_[idx,probes]
    pre=a['starts'][2*N]
    chunks=[x[:pre]]
    drives=[inp[:pre]]
    lens=[dt[:begin[2*N]]]
    answer=distant[idx]+fx[idx]
    for k,j in enumerate(idx[2*N:]):
        b,e=a['starts'][j],lw[end[j]+1]
        y=x[b:e].copy()
        h=inp[b:e].copy()
        if k>=128:
            h[lw[end[j]-1]-b:a['stop'][j]-b]*=-1
            y[a['stop'][j]-b:]-=2*fx[j]
            answer[2*N+k]-=2*fx[j]
        chunks.append(y)
        drives.append(h)
        lens.append(dt[begin[j]:end[j]+1])
    starts=np.r_[a['starts'][:2*N],np.cumsum([len(y) for y in chunks[:-1]])]
    return dict(x=np.vstack(chunks),drive=np.vstack(drives),starts=starts,
                stop=starts+a['stop'][idx]-a['starts'][idx],durations=np.concatenate(lens),
                pairs=a['pairs'][idx],role=role[idx],sign=signs[q][idx],m=a['m'][idx],
                answer=answer,distant=distant[idx],loops=a['loops'][idx])


def learner(seed,samples,drive,bounds,replay=False):
    lib=ctypes.CDLL(str(BASE/('recombine.so' if replay else 'fusion.so')))
    func=lib.fusion_run
    func.argtypes=[ctypes.c_int,ctypes.c_int]+7*[ctypes.c_void_p]
    func.restype=None
    n,d=samples.shape
    assert d in (1,2) and samples.dtype==drive.dtype==np.float64 and bounds.dtype==np.int32
    assert drive.shape==samples.shape and (np.diff(bounds)>0).all() and bounds[-1]==n and bounds[0]>12000
    p=np.zeros((n,M,d))
    log=np.zeros((n,len(FIELDS)))
    init,_,table=params(seed,d)
    arrays=[bounds,samples,drive,init,table,p,log]
    assert all(a.flags.c_contiguous for a in arrays)
    func(d,len(bounds)-1,*[a.ctypes.data for a in arrays])
    return p,log


def execute(seed,domain,case,order):
    a=world(seed,domain,case,order)
    t,b=detect(a)
    p,log=learner(seed,a['x'][t],a['drive'][t],b)
    data=outputs(a,t,b,p)
    ix=data['query'].clip(min=0)
    return dict(seed=seed,domain=domain,case=case,order=order,times=t,bounds=b,
                content=p.astype('f'),log=log.astype('f'),state=log[ix],forecast=p[ix],**data)


def path(s,d,c,o):
    return BASE/'runs'/f'{s}_{d}_{c}_{o}.npz'


if __name__=='__main__':
    s=int(sys.argv[1])
    for d in WORLDS:
        for c in CASES:
            for o in ORDERS:
                np.savez_compressed(path(s,d,c,o),**execute(s,d,c,o))
    print(s,flush=True)
