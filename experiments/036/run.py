from pathlib import Path
import importlib.util
import numpy as np
from pm8.affiliation import dot,sensitivity
from pm8.horizon import Readers,Clock,contract
from pm8.center import calibrate,estimates,apply

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous',BASE.parent/'035'/'run.py')
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
B,N,CASES,world=previous.B,previous.N,previous.CASES,previous.world
SEEDS=range(83600,83620)
METHODS=['Center','Current','History','Fixed','Blend','Add','Full','Live','Old','Raw','Local']
WINDOW=slice(2*B-1024,2*B)

def streams(records):
    """Expose only pre-update response maps to the inference probes."""
    n=len(records)
    def stack(k):return np.stack([r[k] for r in records])
    x=stack('x').reshape(n,N,3,4,2)
    y=stack('y').reshape(n,N,3,4)
    schedule=stack('schedule')
    reader=Readers(stack('init'))
    clock=Clock(n)
    p=np.empty((n,N,2))
    measured=np.empty_like(p)
    u=np.empty_like(y)
    h=np.empty_like(x)
    snapshots=[]
    i=np.arange(n)[:,None]
    blank=np.zeros((n,2))
    def save():
        snapshots.append(np.concatenate([v.reshape(n,-1) for v in (
            reader.u,reader.w,clock.shared,clock.history)],axis=1))
    for t in range(N):
        if t%1024==0:save()
        if t%4==0:
            p[:,t:t+4]=contract(clock.shared,clock.history).reshape(n,4,2)
        u[:,t]=dot(reader.u,x[:,t])
        h[:,t]=sensitivity(reader.w,x[:,t])
        which=(schedule[:,t]>=2).astype(int)
        ids=np.column_stack([np.ones(n,int),2*which])
        source=(schedule[:,t]==1)|(schedule[:,t]==2)
        measured[:,t],_,_=reader.observe(x[i,t,ids],y[i,t,ids],which,source,blank,np.zeros((n,2,4,2)))
        if t%4==3:
            sl=slice(t-3,t+1)
            step=.16*clock.history/(1+dot(clock.history,clock.history)[:,None])
            clock.shared[:]=(clock.shared+(measured[:,sl]-p[:,sl])[...,None]*step[:,None,None,:]).clip(-2,2)
            clock.history=np.column_stack([measured[:,sl][:,::-1].reshape(n,8),clock.history[:,:24]])
    save()
    return dict(p=p,measured=measured,u=u,h=h,state=np.stack(snapshots,1))


def probes(a,p,measured,u,h,state):
    pick=np.random.default_rng([a['seed'],36]).integers(4,size=N).astype('b')
    x=a['x'].reshape(N,3,4,2)
    y=a['y'].reshape(N,3,4)
    b=h[:,1]
    r=y[:,1]-u[:,1]
    i=np.arange(N)
    w=calibrate(p,measured,b[i,pick,None],r[i,pick,None])
    codes=estimates(p,w,b,r,pick)
    eu,eh=u[:,[0,2]],h[:,[0,2]]
    ou,oh=eu.copy(),eh.copy()
    xx=x[B:,[0,2]]
    ou[B:]=dot(state[4,:24].reshape(3,4,2)[[0,2]],xx)
    oh[B:]=sensitivity(state[4,24:72].reshape(3,4,2,2)[[0,2]],xx)
    pred=apply(codes,eu,eh,ou,oh)
    # Only the evaluator generates the twin. Replay the same causal estimate.
    sl=WINDOW
    cause=a['labels'][4+pick[sl]]
    same=a['labels']==cause[:,None]
    impact=dot(a['x'][sl],a['v'])
    twin=a['y'][sl]-2*impact*a['z'][sl][:,a['labels']]*same
    alt=estimates(p[sl],w[sl],b[sl],twin[:,4:8]-u[sl,1],pick[sl])
    tp=apply(alt,eu[sl],eh[sl],ou[sl],oh[sl])[:,0]
    return dict(p=p,measured=measured,state=state,pick=pick,weights=w,pred=pred,
                twin=twin,tp=tp,early=b[i,pick],residual=r[i,pick],codes=codes[:,:3].astype('f'))


def run(records):
    trajectory=streams(records)
    return [probes(a,**{k:v[i] for k,v in trajectory.items()}) for i,a in enumerate(records)]


def load(seed,case):
    with np.load(BASE/'runs'/f'{seed}_{case}.npz') as f:return dict(f)


if __name__=='__main__':
    records=[world(s,c) for s in SEEDS for c in CASES]
    for a,result in zip(records,run(records)):
        np.savez_compressed(BASE/'runs'/f"{a['seed']}_{a['case']}.npz",**a,**result)
        print(a['seed'],a['case'],flush=True)
