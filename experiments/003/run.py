"""Counterfactual view interventions. PYTHONPATH=. python3 experiments/003/run.py SEED."""
import json
from pathlib import Path
import sys
import numpy as np
from pm8.unit import Unit, bias, ridge, H
from pm8.world import make, circ, B, COUNT
from pm8.evidence import Evidence

BASE=Path(__file__).resolve().parent
FIT=slice(16*B,20*B)
CAL=slice(20*B,24*B)
EVENTS=24*B+128+256*np.arange(48)
LIMIT=36*B
CASES=('stable','private','world','both','gain','common')
MODELS=('single','mean','length','peers','oracle')


def phases(seed):
    rng=np.random.default_rng(seed)
    n=B*COUNT+24
    signs=rng.choice([-1,1],size=n+1)[(rng.random(n)<1/192).cumsum()]
    s=rng.uniform(0,2*np.pi)+np.cumsum(.09*signs)
    s1=s.copy()
    for t in EVENTS:
        v=rng.choice([-.09,.09])
        ii=np.arange(-48,96)
        s[t+ii]=s[t-1]+(ii+1)*v
        s1[t+ii]=s[t-1]-np.abs(ii+1)*v
    assert np.array_equal(s[EVENTS-1],s1[EVENTS-1])
    return s,s1


def stack(seed,phase,branch,*,fork_block=24):
    assert 20 <= fork_block <= 24
    x,_,ports,_=make(seed,'ordered',observed_phase=phase)
    other=make(seed,'ordered',observed_phase=branch)[0]
    units=[Unit('anchor') for _ in range(3)]

    def emit(data,sl,learn):
        messages=[]
        for k,u in enumerate(units):
            core=data[sl,[0,1] if k==0 else [3,2]].reshape(-1,8) if k<2 else messages[0]
            extra=ports(k,sl,data[sl,2-k] if k<2 else messages[1])
            z,y=u.emit(core,extra)
            messages.append(z)
            if learn:
                u.update(core,extra)
        return z,y

    for j in range(16):
        emit(x,slice(j*B,(j+1)*B),True)
    z=np.zeros((LIMIT,2))
    y=np.zeros_like(z)
    for j in range(16,fork_block):
        sl=slice(j*B,(j+1)*B)
        z[sl],y[sl]=emit(x,sl,j<20)
    states=[u.last.copy() for u in units]
    sl=slice(fork_block*B,LIMIT)
    z1,y1=z.copy(),y.copy()
    z[sl],y[sl]=emit(x,sl,False)
    for u,old in zip(units,states):
        u.last=old
    z1[sl],y1[sl]=emit(other,sl,False)
    return z,y,z1,y1


def pool(v,exclude):
    weights=(~exclude).astype(float)
    weights[weights.sum(axis=1)==0]=1.
    return (v*weights[:,:,None]).sum(1)/weights.sum(1)[:,None]


def run(seed):
    s,s1=phases(seed)
    views=[stack(10*seed+k,s,s1) for k in range(3)]
    z,y,z1,y1=[np.stack(a,axis=1) for a in zip(*views)]
    gate=Evidence(z,y,FIT,CAL)
    reader=ridge(bias(z[FIT,0]),circ(s[FIT]))
    select=np.arange(len(EVENTS))%3
    mask=np.zeros((LIMIT,3),dtype=bool)
    scale=np.ones((LIMIT,3,1))
    for j,(t,k) in enumerate(zip(EVENTS,select)):
        mask[t:t+96,k]=True
        scale[t:t+96,k]=.5 if j%2 else 1.6
    segments=EVENTS[:,None]+np.arange(64)
    ids=segments-(H+5)
    result=dict(seed=seed,thresholds=gate.limit.tolist(),calibration=gate.calibration.tolist(),cases={})
    checks={}
    for case in CASES:
        real=case in ('world','both')
        private=case in ('private','both','gain')
        shifted=np.zeros_like(mask)
        if case in ('world','common'):shifted[:]=True
        if case=='private':shifted=mask
        if case=='both':shifted=~mask
        gain=scale if case=='gain' else 1.
        x=np.where(shifted[:,:,None],z1,z)*gain
        pred=np.where(shifted[:,:,None],y1,y)*gain
        truth=circ((s1 if real else s)[segments+H])
        code,forecast,world,reject,length,surprise=gate.evaluate(x,pred)
        oracle=mask[H+5:] if private else np.zeros_like(reject)
        estimates=[forecast[:,0],forecast.mean(1),pool(forecast,length),
                   pool(forecast,reject),pool(forecast,oracle)]
        decoded=np.stack([bias(v[ids].reshape(-1,2))@reader for v in estimates],axis=0).reshape(5,len(EVENTS),64,2)
        losses=((decoded-truth[None])**2).sum(-1)
        if case in ('private','world','common'):
            checks[case]=(x[segments],pred[segments],decoded[:4])
        trial=[]
        for i,t in enumerate(EVENTS):
            idx=ids[i,11]
            k=select[i]
            flagged=np.flatnonzero(reject[idx]).tolist()
            expected=[int(k)] if private else []
            q=ids[i,24]
            trial.append(dict(view=int(k),world=int(world[idx]),private=flagged,
                correct=int(world[idx]==real and flagged==expected),
                length_correct=int(world[idx]==real and np.flatnonzero(length[idx]).tolist()==expected),
                local_alarm=int(surprise[idx,k]),early=losses[:,i,:6].mean(1).tolist(),
                later=losses[:,i,6:].mean(1).tolist(),trace=losses[:,i].tolist() if i<3 else None,
                inputs=code[idx].tolist(),inputs24=code[q].tolist(),
                guess=decoded[:,i,24].tolist(),target=truth[i,24].tolist()))
        result['cases'][case]=trial
    for i,k in enumerate(select):
        for a,b in zip(checks['private'][:2],checks['world'][:2]):
            assert np.array_equal(a[i,:,k],b[i,:,k])
    for a,b in zip(checks['common'],checks['world']):
        assert np.array_equal(a,b)
    return result


if __name__=='__main__':
    seed=int(sys.argv[1])
    out=run(seed)
    (BASE/'runs'/f'{seed}.json').write_text(json.dumps(out,allow_nan=False))
    print(seed,'paired checks passed',flush=True)
