"""Unmarked repeats and private disturbances on physically identical input streams."""
import sys
from pathlib import Path
from collections import deque
import numpy as np
from pm8.events import Source
from pm8.unit import taps,bias,ridge
from pm8.revision import Alternatives,history

BASE=Path(__file__).resolve().parent
B=2048
CUT=10*B
N=CUT+4*B
SEEDS=range(81800,81820)
DOMAINS=('signs','angles')
CASES=('repeat','brief','sustained')
MODELS=('hedge','plain','commit','blend','direct','local','original')
LOCAL=5


def world(seed,d):
    rng=np.random.default_rng(seed)
    start=np.cumsum(np.r_[0,rng.integers(6,11,N//6+1)])
    start=start[:np.searchsorted(start,N)]
    idx=np.searchsorted(start,np.arange(N),side='right')-1
    # Three past states for the generator. Visible transitions are well separated.
    v=[]
    while len(v)<len(start)+3:
        if d=='signs':
            x=rng.choice([-1.,1.],2)
        else:
            a=rng.uniform(0,2*np.pi)
            x=np.sqrt(2)*np.array([np.cos(a),np.sin(a)])
        if not v or np.linalg.norm(x-v[-1])>=1.2:
            v.append(x)
    v=np.array(v)
    def signal(one,three):
        return one*three if d=='signs' else (one+three)/np.sqrt(2)
    s=signal(v[idx+2],v[idx])
    waves=np.repeat(s[None],3,axis=0)
    probes=[]
    i=12
    while i+3<len(start):
        left,right,end,after=start[i:i+4]
        mid=rng.integers(left+2,right-2)
        # Probe eligibility uses physical stretches, never the inferred clock.
        train=after<CUT-8*10
        if train or left>=CUT+8*10:
            a=signal(v[i+3],v[i+1])
            b=signal(v[i+3],v[i+2])
            c=signal(v[i+4],v[i+3])
            causes=[rng.integers(3)]*3 if train else range(3)
            for h,cause in enumerate(causes):
                waves[h,mid:mid+1 if cause==1 else right]=a
                if cause==0:
                    waves[h,right:end]=b
                    waves[h,end:after]=c
            if not train:
                probes.append([left,mid,right,end,after])
        i+=rng.integers(12,17)
    q=np.linalg.qr(rng.normal(size=(4,4)))[0]
    state=v[idx+3]
    x=np.column_stack((state,2*rng.normal(size=(N,2))))@q+.08*rng.normal(size=(N,4))
    b=waves+1.1*rng.normal(size=(N,2))
    y=waves+.14*rng.normal(size=(N,2))
    return dict(x=x,b=b,y=y,state=state,signals=waves,probes=np.array(probes),start=start)


def encode(x):
    src=Source()
    src.fit(x[:B])
    z=np.zeros((N,2))
    p=np.zeros(N,bool)
    for j in range(1,11):
        t=slice(j*B,(j+1)*B if j<10 else N)
        z[t],p[t],_=src.emit(x[t])
        if j<10:
            src.fit(x[t])
    return z,p


def context(b,y,t):
    return np.column_stack((taps(b,t),taps(y,t-1)))


def fit(z,p,b,y):
    at,c,e=history(z[:CUT],p[:CUT],y[:CUT])
    upper=Alternatives()
    heads=deque(maxlen=4)
    for j in range(1,10):
        use=(at//B==j)
        t=at[use]
        upper.inputs(c[use],e[use])
        if j>=2:
            down,*_=upper.propose(c[use],e[use])
            heads.append((context(b,y,t),down,y[t]))
        upper.fit(y[t])
    local,down,target=(np.concatenate(a) for a in zip(*heads))
    weights=[ridge(bias(np.column_stack((local,x))),target) for x in down.transpose(1,0,2)]
    weights.append(ridge(bias(local),target))
    return upper,weights


def test(z,p,b,y,upper,weights):
    at,c,e=history(z,p,y)
    keep=at>=CUT
    t=at[keep]
    upper.inputs(c[keep],e[keep])
    down,age,chosen,support=upper.propose(c[keep],e[keep])
    local=context(b,y,t)
    head=[bias(np.column_stack((local,x))) for x in down.transpose(1,0,2)]
    forecasts=[x@w for x,w in zip(head,weights)]
    forecasts.extend((bias(local)@weights[LOCAL],head[0]@weights[1]))
    return dict(pred=np.stack(forecasts,1),age=age,chosen=chosen,support=support,
                down=down,evidence=e[keep])


def simulate(seed,d):
    w=world(seed,d)
    z,p=encode(w['x'])
    upper,weights=fit(z,p,w['b'][0],w['y'][0])
    results=[test(z,p,b,y,upper,weights) for b,y in zip(w['b'],w['y'])]
    out={k:np.stack([a[k] for a in results]) for k in results[0]}
    t=np.flatnonzero(p[CUT:])+CUT
    pair=w['probes'][:,2:4]
    # The local forecast exists at every origin. Hidden labels are used only to score.
    scored=[]
    for case,r in enumerate(results):
        model=r['pred']
        local=bias(context(w['b'][case],w['y'][case],pair.ravel()))@weights[LOCAL]
        block=np.repeat(local[:,None],len(MODELS),axis=1)
        ok=p[pair.ravel()]
        block[ok]=model[np.searchsorted(t,pair.ravel()[ok])]
        scored.append(block.reshape(len(pair),2,len(MODELS),2))
    out.update(seed=seed,at=t,probes=w['probes'],scored=np.stack(scored),z=z[CUT:],
               state=w['state'][CUT:],x=w['x'][CUT:],y=w['y'][:,CUT:],b=w['b'][:,CUT:],
               signals=w['signals'][:,CUT:],heads=np.stack(weights[:5]),local=weights[-1])
    return out


def path(seed,d):
    return BASE/'runs'/f'{seed}_{d}.npz'


if __name__=='__main__':
    s=int(sys.argv[1])
    for d in DOMAINS:
        np.savez_compressed(path(s,d),**simulate(s,d))
