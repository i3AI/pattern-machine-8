"""Continuous candidate learning with rapid selection among retained predictions."""
from importlib import import_module
from pathlib import Path
import sys
import numpy as np
from pm8.connections import history
from pm8.repertoire import PACKET, Repertoire, Route, errors
from pm8.unit import bias,taps

prev=import_module('experiments.014.run')
BASE=Path(__file__).resolve().parent
B,START,LENGTH,block=prev.B,prev.START,prev.LENGTH,prev.block
N=B*LENGTH
DOMAINS=('products','sums')
MODELS=('two','one','zero','latest','fixed','informed','alone')
PACKETS=B//PACKET


def world(seed,d):
    rng=np.random.default_rng(seed)
    n=START+N+1
    lags=np.array([rng.choice(np.arange(1,5),2,replace=False) for _ in range(2)])
    changes=[int(rng.integers(10*B,11*B)),int(rng.integers(21*B,22*B))]
    while True:
        tick=changes[-1]+int(rng.integers(512,2049))
        if tick>=N:
            break
        changes.append(tick)
    task=np.searchsorted(changes,np.arange(n)-START,side='right')%2
    shape=(2,n,2)
    clean=rng.choice([-1.,1.],shape) if d=='products' else rng.normal(size=shape)
    delayed=[a[np.maximum(0,np.arange(n)-h[task])] for a,h in zip(clean,lags)]
    if d=='products':
        signal=(clean[0]*delayed[0])*(clean[1]*delayed[1])
    else:
        signal=(delayed[0]+delayed[1])/np.sqrt(2)
    slow=np.cumprod(np.where(rng.random((n,2))<.01,-1.,1.),axis=0)
    def observe(a):
        return a @ np.linalg.qr(rng.normal(size=(2,2)))[0]+rng.normal(0,.06,a.shape)
    x=np.stack([observe(a) for a in clean])
    y=observe(2.5*slow+np.vstack([np.zeros((1,2)),signal[:-1]]))
    return x,y,lags,np.array(changes),task[START:START+N]


def initial(seed):
    base=np.zeros((13,2))
    base[:2]=np.eye(2)
    return Route(tuple(prev.initial(seed)),base)


def encode(v):
    return np.r_[prev.prev.pack(v.lower).ravel(),v.base.ravel(),prev.pack(v.reader)]


def inputs(x,y,i):
    t=block(i)
    return [history(a,t) for a in x],bias(taps(y,t)),y[t+1]


def stream(seed,x,y,stop=LENGTH):
    # The learner never receives the switch schedule. The complete log of
    # proposals is retained by the evaluator, not by a deployment.
    live=initial(seed)
    banks=[Repertoire(k) for k in (2,1,0)]
    keep={}
    log=[]
    stored=np.full((stop,3,2),-1,dtype=int)
    selected=np.zeros((stop,3,PACKETS),dtype=int)
    for i in range(stop):
        local,ctx,target=inputs(x,y,i)
        log.append(live)
        forecasts={-1:ctx @ live.base}
        for k,version in keep.items():
            forecasts[k]=version.predict(local,ctx)[0]
        forecasts[i],z=live.predict(local,ctx)
        losses={k:errors(v,target) for k,v in forecasts.items()}
        for j,bank in enumerate(banks):
            stored[i,j,:len(bank.ids)]=bank.ids
            # Vectorized one-packet shift. Only strictly earlier losses choose.
            selected[i,j]=bank.select(losses,i)
            if i+1<stop:
                bank.retain(losses,i)
        if i+1<stop:
            keep={k:live if k==i else keep[k] for bank in banks for k in bank.ids}
            live=live.refit(local,ctx,z,target)
    return log,stored,selected


def routes_at(i,selected,tasks,first_return):
    tick=i*B+np.arange(B)
    ids=np.repeat(selected[i],PACKET,axis=1)
    current=np.full(B,i)
    informed=np.where(tick<first_return,i,np.where(tasks[tick]==0,9,20))
    return np.vstack([ids,current,current if i<10 else np.full(B,9),informed,np.full(B,-1)])


def evaluate(log,stored,selected,x,y,task,changes):
    # Counterfactual evaluation is fully downstream of all learning.
    frozen=stored[21,0].copy()
    pred=np.empty((len(MODELS),N,2))
    immutable=np.empty((2,N,2))
    for i,version in enumerate(log):
        local,ctx,_=inputs(x,y,i)
        ix=slice(i*B,(i+1)*B)
        ids=routes_at(i,selected,task,changes[1])
        v={-1:ctx @ version.base}
        for k in np.union1d(ids,frozen):
            if k>=0:
                v[k]=log[k].predict(local,ctx)[0]
        for j,row in enumerate(ids):
            for k in np.unique(row):
                pred[j,ix][row==k]=v[k][row==k]
        for j,k in enumerate(frozen):
            immutable[j,ix]=v[k]
    return pred,immutable


def run(seed,d):
    x,y,lags,changes,task=world(seed,d)
    log,stored,selected=stream(seed,x,y)
    pred,immutable=evaluate(log,stored,selected,x,y,task,changes)
    target=y[START+1:]
    loss=((pred-target)**2).mean(2)
    oldloss=((immutable-target)**2).mean(2)
    label=[]
    for i in [8,19]:
        v=oldloss[:,i*B:(i+2)*B].mean(1)
        v[stored[21,0]<0]=np.inf
        label.append(v.argmin() if np.isfinite(v).any() else -1)
    # Exact packet sums plus individual event windows for sub-packet cuts.
    events=changes[1:][changes[1:]+512<=N]
    ix=events[:,None]+np.arange(512)
    rows=events[:,None]+np.array([0,15,31,32,63,96,127,160,255,511])
    def summarize(v):
        return v.reshape(len(v),-1,PACKET).sum(2)
    return dict(seed=seed,domain=d,lags=lags,changes=changes,events=events,
                routes=np.stack([encode(v) for v in log]),stored=stored,selected=selected,
                packet_loss=summarize(loss),old_packet=summarize(oldloss),
                event_loss=loss[:,ix],original_loss=oldloss[:,ix],label=np.array(label),
                return_loss=loss[:,changes[1]:].sum(1),sample=rows,
                pred=pred[:,rows],old=immutable[:,rows],inputs=x[:,START+rows],
                target=target[rows],reading=y[START+rows])


if __name__=='__main__':
    s=int(sys.argv[1])
    for d in DOMAINS:
        a=run(s,d)
        np.savez_compressed(BASE/'runs'/f'{s}_{d}.npz',**a)
        print(s,d,a['stored'][21,0],a['label'],np.round(1-a['return_loss']/a['return_loss'][-1],3),flush=True)
