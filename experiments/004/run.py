"""Compare peer reliability without exposing source identity to the learner."""
from importlib import import_module
import json
from pathlib import Path
import sys
import numpy as np
from pm8.unit import bias, ridge, taps, H
from pm8.world import circ
from pm8.votes import Council
from pm8.evidence import align

prior=import_module('experiments.003.run')
FIT,CAL,EVENTS,N=prior.FIT,prior.CAL,prior.EVENTS,prior.LIMIT
BASE=Path(__file__).resolve().parent
DOMAINS=('dials','motion')
CASES=('clean','turn','copies','single','echo')
MODELS=('average','equal','linear','learned','lineage')


def motion(seed):
    rng=np.random.default_rng(seed)
    shocks=rng.normal(0,.025,(N,2))
    x=np.zeros((N,2))
    v=np.zeros(2)
    for t in range(1,N):
        v=.94*v-.004*x[t-1]+shocks[t]
        x[t]=x[t-1]+v
    alt=x.copy()
    for start in EVENTS:
        v=-(x[start-1]-x[start-2])
        for t in range(start,start+96):
            v=.94*v-.004*alt[t-1]+shocks[t]
            alt[t]=alt[t-1]+v
    norm=np.sqrt((x[FIT]**2).mean())
    x/=norm
    alt/=norm
    views=[]
    for k in range(3):
        noise=rng.normal(0,.09,x.shape)
        a,b=x+noise,alt+noise
        idx=np.arange(FIT.start+5,FIT.stop-H)
        model=ridge(bias(taps(a,idx)),a[idx+H])
        def predict(z):
            return bias(taps(z,np.arange(5,N).clip(5)))@model
        views.append((a,np.vstack((np.zeros((5,2)),predict(a))),b,np.vstack((np.zeros((5,2)),predict(b)))))
    return x,alt,views


def generate(seed,domain):
    if domain=='motion':
        return motion(seed)
    s,s1=prior.phases(seed)
    return circ(s),circ(s1),[prior.stack(10*seed+k,s,s1) for k in range(3)]


def run(seed,domain):
    truth,turned,views=generate(seed,domain)
    z,y,z1,y1=[np.stack(a,axis=1) for a in zip(*views)]
    rng=np.random.default_rng(seed+167)
    repeated=seed%3
    single=(repeated+1)%3
    source=rng.permutation([repeated]*5+[single,(single+1)%3])
    iscopy=source==repeated
    frames=np.stack([np.linalg.qr(rng.normal(size=(2,2)))[0] for _ in source])
    noise=rng.normal(0,.025,(N,7,2))
    noise_y=rng.normal(0,.025,(N,7,2))
    def transmit(raw,err):
        return np.einsum('tij,ijk->tik',raw[:,source],frames)+err
    a,b=transmit(z,noise),transmit(y,noise_y)
    c,d=transmit(z1,noise),transmit(y1,noise_y)
    model=Council(a,FIT,CAL)
    reader=ridge(bias(a[FIT,0]),truth[FIT])
    scale=float(np.mean(np.sum(truth[FIT]**2,axis=1)))
    lineage=1/(3*np.bincount(source)[source])
    equal=np.ones(7)/7
    result=dict(seed=seed,domain=domain,source=source.tolist(),weights=model.weight.tolist(),
                copy_mass=float(model.weight[iscopy].sum()),cov=model.cov.tolist(),scale=scale,cases={})
    ts=EVENTS[:,None]+np.arange(64)
    idx=ts-5
    for key,alter in [('clean',np.zeros(7,bool)),('turn',np.ones(7,bool)),('copies',iscopy),
                      ('single',source==single),('echo',iscopy|(source==single))]:
        x=np.where(alter[None,:,None],c,a)
        forecast=np.where(alter[None,:,None],d,b)
        agree,est=model.prepare(x,forecast)
        target=(turned if key=='turn' else truth)[ts+H]
        stats={}
        for name,w,vote in zip(MODELS,[equal,equal,model.weight,model.weight,lineage],[False,True,False,True,True]):
            out,weights,fallback=model.pool(agree,est,w,vote)
            decoded=(bias(out)@reader)[idx]
            loss=np.sum((decoded-target)**2,axis=2)/scale
            stats[name]=dict(early=loss[:,:6].mean(1).tolist(),later=loss[:,6:].mean(1).tolist(),
                fallback=float(fallback[idx[:,6:]].mean()),pred=decoded[:,24].tolist(),
                mass=weights[idx[:,24]][:,iscopy].sum(1).tolist())
        result['cases'][key]=dict(models=stats,target=target[:,24].tolist(),
                                  messages=align(x[ts[:,24]],model.maps).tolist())
    return result


if __name__=='__main__':
    s=int(sys.argv[1])
    for domain in DOMAINS:
        data=run(s,domain)
        (BASE/'runs'/f'{s}_{domain}.json').write_text(json.dumps(data,allow_nan=False))
        print(s,domain,flush=True)
