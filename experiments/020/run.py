"""Paired teaching directions and counterfactual changes of recent content."""
from pathlib import Path
import sys
import numpy as np
from pm8.recall import BLOCK
from pm8.relevance import Controller,apply
from pm8.unit import quant

BASE=Path(__file__).resolve().parent
SEEDS=range(82000,82020)
DOMAINS=('pitch','motion')
TRAIN=10*BLOCK
N=TRAIN+4*BLOCK
METHODS=('weighted','hard','first','direct','tensor','recall','displaced','value','local','informed')
LOCAL=8


def world(seed):
    rng=np.random.default_rng(seed)
    signs=rng.choice([-1,1],(N,6))
    parity=np.ones(N,int)
    parity[TRAIN::2]=-1
    signs[:,5]=parity*signs[:,:5].prod(1)
    mix=np.linalg.qr(rng.normal(size=(6,6)))[0]
    cue=quant(signs@mix+.1*rng.normal(size=(N,6)))
    lags=rng.choice(6,2,replace=False)
    votes=lags[((signs[:,[0,2]]*signs[:,[1,3]])<0).astype(int)]
    weights=np.eye(6)[votes].mean(1)
    unused=rng.choice(np.setdiff1d(np.arange(6),lags),N)
    streams={}
    for d in DOMAINS:
        if d=='pitch':
            clean=rng.uniform(-np.sqrt(3),np.sqrt(3),(N+5,1))
            step=rng.choice([-1.,1.],(N,1))
        else:
            angle=rng.uniform(0,2*np.pi,N+5)
            clean=np.sqrt(2)*np.column_stack((np.cos(angle),np.sin(angle)))
            angle=rng.uniform(0,2*np.pi,N)
            step=np.column_stack((np.cos(angle),np.sin(angle)))
        clean[TRAIN+5:]*=2
        observed=clean+.04*rng.normal(size=clean.shape)
        index=np.arange(N)[:,None]+5-np.arange(6)
        noise=.08*rng.normal(size=(N,clean.shape[1]))
        streams[d]=dict(history=observed[index],clean=clean[index],step=step,
                        y=apply(weights,clean[index])+noise,noise=noise)
    return dict(signs=signs,cue=cue,lags=lags,votes=votes,weights=weights,unused=unused,
                odd=parity<0,streams=streams)


def learn(w,teacher):
    unit=Controller()
    source=w['streams'][teacher]
    scores=[]
    record=[]
    for j in range(10):
        t=slice(j*BLOCK,(j+1)*BLOCK)
        cue,h,y=w['cue'][t],source['history'][t],source['y'][t]
        z=unit.send(cue) if j else None
        if z is not None:
            record.append(z)
        if j>=2:
            estimate=unit.forecast(cue,h,unit.weights(cue,z))
            pred=np.concatenate((estimate,apply(w['weights'][t],h)[:,None]),axis=1)
            scores.append(((pred-y[:,None])**2).sum((0,2)))
        unit.update(cue,h,y,z)
    return unit,np.stack(scores),np.concatenate(record)


def evaluate(unit,w,listener,teaching):
    stream=w['streams'][listener]
    test=slice(TRAIN,None)
    q=w['cue'][test]
    z=unit.send(q)
    weights=unit.weights(q,z)
    h=stream['history'][test]
    informed=w['weights'][test]
    def predict(cue,x,wt,ref):
        return np.concatenate((unit.forecast(cue,x,wt),apply(ref,x)[:,None]),axis=1)
    pred=predict(q,h,weights,informed)
    held=w['odd'][test]
    edits=[]
    for pos in (w['votes'][test,0],w['unused'][test]):
        edited=h[held].copy()
        edited[np.arange(len(edited)),pos[held]]+=stream['step'][test][held]
        edits.append(predict(q[held],edited,weights[held],informed[held]))
    swapped=informed.copy()
    swapped[:,w['lags']]=informed[:,w['lags'][::-1]]
    return dict(pred=pred,edits=np.stack(edits),history=h,step=stream['step'][test],
                target=stream['y'][test],clean=stream['clean'][test],cue=q,signs=w['signs'][test],
                lags=w['lags'],votes=w['votes'][test],unused=w['unused'][test],odd=held,
                ref=informed,weights=weights,z=z,swapped=apply(swapped,stream['clean'][test])+stream['noise'][test],
                heads=unit.readers,original=unit.first,tensor=unit.tensor,base=unit.local,
                maps=np.stack([m.transform[1] for m in unit.senders[:2]]),
                mu=unit.senders[0].transform[0],training=teaching)


def path(seed,teacher,listener):
    return BASE/'runs'/f'{seed}_{teacher}_{listener}.npz'


if __name__=='__main__':
    s=int(sys.argv[1])
    w=world(s)
    for teacher in DOMAINS:
        controller,training,_=learn(w,teacher)
        for listener in DOMAINS:
            data=evaluate(controller,w,listener,training)
            np.savez_compressed(path(s,teacher,listener),seed=s,**data)
