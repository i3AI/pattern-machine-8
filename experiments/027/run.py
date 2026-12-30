"""Continuous prefix, then 32 independent probes of its final state."""
from pathlib import Path
import sys,ctypes
import numpy as np
from pm8.stream import arrivals,timing
BASE=Path(__file__).resolve().parent
SEEDS=range(82700,82720)
WORLDS=('tone','path')
CASES=('aligned','conflict')
ORDERS=('AB','BA')
METHODS=('Parts','Whole','Slots','Fixed','Wide','Local','Old','Broken','Long','Copy')
N=1152
K=16
M=len(METHODS)


def world(seed,domain,case,order):
    rng=np.random.default_rng([seed,WORLDS.index(domain)])
    perm=rng.permutation(8)
    test=np.array([(i,perm[(i+j)%8]) for j in range(2) for i in range(8)])
    train=np.array([(i,q) for i in range(8) for q in range(8) if q not in (perm[i],perm[(i+1)%8])])
    pairs=np.vstack([*[rng.permutation(train) for _ in range(48)],test,test])
    sign=1 if order=='AB' else -1
    m=sign*np.repeat([1,-1,1,-1],[N,N,K,K])
    loops=rng.integers(1,4,2*N+K)
    loops=np.r_[loops,loops[-K:]]
    c,q=pairs.T
    if domain=='tone':
        tags=np.array([-4,-3,-2,-1,1,2,3,4])[:,None]
        f,g=[rng.permutation([-1]*4+[1]*4) for _ in range(2)]
        alt=g.copy()
        for v in (-1,1):
            alt[rng.choice(np.flatnonzero(g==v),2,replace=False)]*=-1
        gq=np.where((case=='conflict')&(m<0),alt[q],g[q])
        answer=(4*m*f[c]*gq)[:,None]
    else:
        a=np.arange(8)*np.pi/4
        unit=np.column_stack((np.cos(a),np.sin(a)))
        tags=3*unit
        f,g=rng.permutation(8),rng.permutation(8)
        alt=-g
        gq=np.where((case=='conflict')&(m<0),alt[q],g[q])
        answer=(4*m[:,None])*unit[(f[c]+gq)%8]
    axis=np.eye(tags.shape[1])[0]
    zero=axis*0
    levels=[]
    starts=[]
    for i,(ci,qi) in enumerate(pairs):
        starts.append(len(levels))
        levels.extend([zero,tags[ci],zero,3*m[i]*axis,zero]+[-6*axis,zero]*loops[i]+
                      [tags[qi],zero,6*axis,zero,answer[i]])
    levels=np.stack(levels)
    durations=rng.integers(4,9,starts[-K])
    durations=np.r_[durations,durations[starts[2*N]:]]
    begins=np.r_[0,durations.cumsum()]
    stop=begins[np.r_[starts[1:],len(levels)]-1]
    start=begins[starts]
    x=np.repeat(levels,durations,axis=0)
    noise=rng.normal(0,.008,x[:start[-K]].shape)
    x+=np.vstack([noise,noise[start[2*N]:]])
    return dict(pairs=pairs,m=m,loops=loops,f=f,g=g,alt=alt,answer=answer,
                starts=start,stop=stop,durations=durations,x=x)


def detect(a):
    x=a['x']
    start=a['starts'][2*N:]
    end=np.r_[start[1:],len(x)]
    n=start[0]
    # Detector requires the current step and 64 preceding steps.
    train=arrivals(x[:n])
    branches=[arrivals(np.vstack((x[n-65:n],x[b:e])))-65+b for b,e in zip(start,end)]
    return np.concatenate([train,*branches]),np.cumsum([len(train),*map(len,branches)],dtype=np.int32)


def params(seed,d):
    rng=np.random.default_rng([seed,26])
    def init(r):
        return rng.normal(0,.1,(128*(d+1),r))
    return init(2),init(4),rng.integers(0,256,(6,4*d,64),dtype=np.uint8)


def learner(seed,samples,bounds,whole=False):
    lib=ctypes.CDLL(str(BASE/('whole.so' if whole else 'parts.so')))
    func=lib.simulate
    func.argtypes=[ctypes.c_int,ctypes.c_int]+8*[ctypes.c_void_p]
    func.restype=None
    n,d=samples.shape
    assert d in (1,2) and samples.dtype==np.float64 and bounds.dtype==np.int32
    assert (np.diff(bounds)>0).all() and bounds[-1]==n and bounds[0]>12000
    p=np.zeros((n,M,d))
    meta=np.empty((n,7),np.int32)
    state=np.empty((n,2+2*d))
    arrays=[bounds,samples,*params(seed,d),p,meta,state]
    assert all(a.flags.c_contiguous for a in arrays)
    func(d,len(bounds)-1,*[a.ctypes.data for a in arrays])
    return p,meta,state


def gain(values,steps):
    den=np.einsum('ijk,ijk->j',values,values)+.001*steps.size
    g=np.einsum('ijk,ik->j',values,steps)/den
    g[6]=g[0]
    return g


def outputs(a,t,bounds,p):
    x=a['x']
    starts=a['starts'][2*N:]
    n=starts[0]
    base=t[:bounds[0]]
    due,pos=timing(base,n)
    down=np.zeros((n-1,M,x.shape[1]))
    down[due]=p[pos]
    delta=np.diff(x[:n],axis=0)
    gains=np.zeros(((n-2)//128+1,M))
    for k in range(1,len(gains)):
        r=slice(max(0,128*k-1024),128*k)
        gains[k]=gain(down[r],delta[r])
    times=a['stop']-1
    idx=np.searchsorted(base,times,side='right')-1
    timed=[]
    for h,(b,v,w) in enumerate(zip(starts,bounds,bounds[1:])):
        tick=times[2*N+h]
        u=np.searchsorted(t[v:w],tick,side='right')+v-1
        assert u>=v+1
        idx[2*N+h]=u
        # Map this branch onto the training clock. Any refit uses only its prefix.
        boundary=(n+tick-b)//128*128
        if boundary<n-1:
            g=gains[boundary//128]
        else:
            bt=np.r_[base[-2:],t[v:w]-b+n]
            offers,which=timing(bt,boundary+1)
            mask=(offers>=n-1)&(offers<boundary)
            rows=np.r_[bounds[0]-2,bounds[0]-1,np.arange(v,w)]
            r=boundary-1024
            values=np.zeros((1024,M,x.shape[1]))
            values[:n-1-r]=down[r:]
            values[offers[mask]-r]=p[rows[which[mask]]]
            g=gain(values,np.diff(np.vstack([x[r:n],x[b:b+boundary-n+1]]),axis=0))
        ok=tick-t[u]+1==t[u]-t[u-1]
        timed.append(g*ok)
    assert (idx[-2*K:]>=bounds[0]).all()
    return dict(query=idx,gains=gains,probe_gain=np.stack(timed),due=due,pos=pos)


def execute(seed,domain,case,order):
    a=world(seed,domain,case,order)
    times,bounds=detect(a)
    p,meta,state=learner(seed,a['x'][times],bounds)
    data=outputs(a,times,bounds,p)
    # Keep all event forecasts plus exact double precision at evaluated endings.
    ix=data['query'].clip(min=0)
    return dict(seed=seed,domain=domain,case=case,order=order,times=times,bounds=bounds,
                content=p.astype('f'),meta=meta.astype('i2'),state=state[ix],forecast=p[ix],**data)


def path(s,d,c,o):
    return BASE/'runs'/f'{s}_{d}_{c}_{o}.npz'


if __name__=='__main__':
    s=int(sys.argv[1])
    for d in WORLDS:
        for c in CASES:
            for o in ORDERS:
                np.savez_compressed(path(s,d,c,o),**execute(s,d,c,o))
    print(s,flush=True)
