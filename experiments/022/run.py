"""Paired streams, delayed learning and silent readers from three earlier refits."""
from pathlib import Path
import sys
from copy import deepcopy
import numpy as np
from pm8.cascade import window
from pm8.unit import quant
from pm8.relevance import apply
from pm8.scale import RegulatedCascade,rms

BASE=Path(__file__).resolve().parent
SEEDS=range(82200,82220)
DOMAINS=('pitch','motion')
METHODS=('matched','weight','activity','free','freeze')
B=1024
N=32
AGES=(6,12,20)
AMPLITUDE=np.repeat([1.,1.75,.55,1.,1.75],[12,4,4,8,4])
CUT=B*N
END=CUT+B
TEST=np.arange(5,B)
TRANSFER=(1.,1.75)


def cue(rng,lower):
    signs=rng.choice([-1,1],(END+5,6))
    signs[:,5]=signs[:,:5].prod(1)
    signs[5+CUT:,5]*=-1
    read=signs.copy()
    if lower:
        read[5+20*B:,[2,4]]=signs[5+20*B:,[4,2]]
    transform=np.linalg.qr(rng.normal(size=(6,6)))[0]
    q=quant(read@transform+rng.normal(0,.10,read.shape))
    slots=rng.choice(6,2,replace=False)
    a,b=signs[:,0]*signs[:,1],signs[:,2]*signs[:,3]
    weights=np.zeros_like(q)
    weights[:,slots[0]]=(a+b)*.5
    weights[:,slots[1]]=(a-b)*.5
    return dict(q=q[5:],signs=signs,read=read,w=weights,slots=slots)


def content(rng,d,n,dim):
    if d=='pitch':
        return rng.uniform(-np.sqrt(3),np.sqrt(3),(n,6,1))
    angle=rng.uniform(0,2*np.pi,(n,6))
    return np.sqrt(2)*np.stack([np.cos(angle),np.sin(angle)],axis=2)


def world(seed,teacher):
    rng=np.random.default_rng(seed)
    lo,hi=cue(rng,True),cue(rng,False)
    def stream(d,start,n,amps):
        dim=DOMAINS.index(d)+1
        clean=content(rng,d,n+5,dim)
        noise=rng.normal(0,.04,clean.shape)
        error=rng.normal(0,.08,(n,dim))
        a=lo['w'][start:start+n+5]
        b=hi['w'][start+5:start+5+n]
        def given(level):
            v=clean*np.broadcast_to(level,(n+5,))[:,None,None]
            observed=v+noise
            def target(x):
                return apply(b,window(apply(a,x)))
            y0=target(v)
            return dict(x=observed[5:],y=y0+error,truth=y0,informed=target(observed),
                        lo=lo['q'][start:start+n],hi=hi['q'][start:start+n])
        return [given(scale) for scale in amps]
    train=stream(teacher,0,CUT,[np.r_[np.ones(5),np.repeat(AMPLITUDE,B)]])[0]
    test=stream(DOMAINS[1-DOMAINS.index(teacher)],CUT,B,TRANSFER)
    age=np.abs(hi['w'][5+12*B:5+13*B]).argmax(1)
    new=np.arange(B)>=age
    t=slice(12*B,13*B)
    twin=train['y'][t]+(1/1.75-1)*train['truth'][t]*new[:,None]
    return dict(train=train,test=test,twin=twin,first=int(new.argmax()),lo=lo,hi=hi)


def forecasts(upper,hi,history):
    return np.stack([apply(reader.weights(hi),history) for reader in upper],1)


def pack(v):
    return np.rint((v+3)*10.5).astype(np.uint8)


def run(w,policy):
    train=w['train']
    model=RegulatedCascade(policy)
    old=[]
    rows=[]
    for i in range(N):
        t=slice(i*B,(i+1)*B)
        lo,hi,x,y=(train[k][t] for k in ('lo','hi','x','y'))
        pred,h,a,b=model.predict(lo,hi,x)
        # A zero placeholder is masked until the corresponding reader exists.
        out=np.zeros((B,4,x.shape[-1]))
        out[:,0]=pred
        if old:
            out[:,1:len(old)+1]=forecasts(old,hi,h)
        gain,ret=model.refit(lo,hi,x,h,a,b,y,policy=='freeze' and i>=12)
        if i+1 in AGES:
            old.append(deepcopy(model.upper))
        stats=[rms(apply(a,x)),rms(h[:,0]),np.sqrt((a*a).sum(1).mean())]
        rows.append(dict(pred=out.astype('f'),messages=pack(h[:,0]),gain=gain,stats=stats,
                         returns=pack(ret) if ret is not None else np.full((B-5,x.shape[-1]),255,'u1'),
                         states=np.stack((model.lower.snapshot(),model.upper.snapshot()))))
    result={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    transfer=[]
    for s in w['test']:
        issued=quant(apply(model.lower.weights(s['lo']),s['x']))
        transfer.append(forecasts([model.upper]+old,s['hi'][5:],window(issued)))
    result['transfer']=np.stack(transfer).astype('f')
    return result


def path(seed,d):
    return BASE/'runs'/f'{seed}_{d}.npz'


def simulate(w):
    results=[run(w,m) for m in METHODS]
    return {k:np.stack([r[k] for r in results]) for k in results[0]}


if __name__=='__main__':
    seed=int(sys.argv[1])
    for d in DOMAINS:
        w=world(seed,d)
        np.savez_compressed(path(seed,d),seed=seed,**simulate(w))
