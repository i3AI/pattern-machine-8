"""One shared prefix and two counterfactual changes of speed."""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np
from pm8.unit import taps
from pm8.events import Source,Slow,Listener

BASE=Path(__file__).resolve().parent
B=2048
K=10
N=(K+3)*B
DOMAINS=('signs','angles')
SPEEDS=('fast','slow')
CLOCKS=('change','raw','fixed','dense','oracle')
MODELS=CLOCKS+('timing','late','local','first')
SEEDS=range(81700,81720)


def world(seed,domain,speed):
    rng=np.random.default_rng(seed)
    # Enough event values even at the shortest possible duration.
    n=N//3+6
    if domain=='signs':
        v=rng.choice([-1.,1.],(n,2))
        rel=v[2:-1]*v[:-3]
    else:
        phi=rng.uniform(0,2*np.pi,n)
        v=np.sqrt(2)*np.column_stack((np.cos(phi),np.sin(phi)))
        rel=(v[2:-1]+v[:-3])/np.sqrt(2)
    u=rng.random(n)
    q=np.linalg.qr(rng.normal(size=(4,4)))[0]
    start=[]
    t=0
    while t<N:
        lo,span=(6,5) if t<K*B else ((3,2) if speed=='fast' else (14,5))
        start.append(t)
        t+=lo+int(span*u[len(start)-1])
    onset=np.zeros(N,bool)
    onset[start]=True
    event=onset.cumsum()-1
    states=v[event+3]
    x=np.column_stack((states,2*rng.normal(size=(N,2))))@q+.08*rng.normal(size=(N,4))
    b=rel[event]+1.1*rng.normal(size=(N,2))
    y=rel[event]+.14*rng.normal(size=(N,2))
    return dict(x=x,b=b,y=y,onset=onset,state=states)


class Circuit:
    def __init__(self,x):
        self.source=Source()
        self.source.fit(x)
        self.slow={k:Slow(8 if k=='dense' else 1) for k in CLOCKS}
        self.readers={k:Listener() for k in MODELS[:-1]}
        self.first=None

    def predict(self,x,local,onset,j):
        z,p,raw=self.source.emit(x)
        pulses=dict(change=p,raw=raw,fixed=np.arange(len(z))%8==0,
                    dense=np.ones(len(z),bool),oracle=onset.copy())
        if j==1:
            pulses['oracle'][0]=True
        pred={}
        for k,unit in self.slow.items():
            down,prior=unit.emit(z,pulses[k])
            pred[k]=self.readers[k].forecast(local,pulses[k],down)
            if k=='change':
                pred['timing']=self.readers['timing'].forecast(local,p)
                pred['late']=self.readers['late'].forecast(local,p,prior)
                pred['first']=self.readers[k].forecast(local,p,down,self.first)
                feedback=down
        pred['local']=self.readers['local'].forecast(local,np.zeros_like(p))
        self.pulses=pulses
        return dict(pred=np.stack([pred[k] for k in MODELS],1),z=z,feedback=feedback,
                    pulses=np.stack(list(pulses.values()),1),
                    thresholds=np.array([self.source.threshold,self.source.raw]))

    def update(self,x,y,j):
        self.source.fit(x)
        for k,unit in self.slow.items():
            unit.fit(y[self.pulses[k]])
        if j>=2:
            for reader in self.readers.values():
                reader.fit(y)
        if j==5:
            self.first=self.readers['change'].weights


def block(circuit,w,j):
    i=np.arange(j*B,(j+1)*B)
    local=np.column_stack((taps(w['b'],i),taps(w['y'],i-1)))
    out=circuit.predict(w['x'][i],local,w['onset'][i],j)
    circuit.update(w['x'][i],w['y'][i],j)
    return out


def simulate(seed,d):
    w=world(seed,d,'fast')
    c=Circuit(w['x'][:B])
    prefix=[block(c,w,j) for j in range(1,K)]
    for speed in SPEEDS:
        branch=deepcopy(c)
        w=world(seed,d,speed)
        hist=prefix+[block(branch,w,j) for j in range(K,K+3)]
        result={k:np.stack([h[k] for h in hist]) for k in hist[0]}
        # Record all scored blocks, with full precision squared error sums.
        target=w['y'][B:].reshape(-1,B,1,2)
        err=((result['pred']-target)**2).mean(-1)
        result['loss']=err.sum(1)
        keep=slice(K-3,None)
        for k in ('z','feedback','pulses','pred'):
            result[k]=result[k][keep].reshape(-1,*result[k].shape[2:]).astype(
                bool if k=='pulses' else np.float32)
        result.update({k:v[(K-2)*B:].astype(bool if k=='onset' else np.float32) for k,v in w.items()})
        yield speed,result


def filename(seed,d,speed):
    return BASE/'runs'/f'{seed}_{d}_{speed}.npz'


if __name__=='__main__':
    s=int(sys.argv[1])
    for d in DOMAINS:
        for speed,result in simulate(s,d):
            np.savez_compressed(filename(s,d,speed),seed=s,**result)
