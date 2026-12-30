"""Choose hidden endpoints in two paired fast streams, with no boundary labels."""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np
from pm8.alignment import Alignment
from pm8.relevance import apply
from pm8.cascade import window
from pm8.unit import quant

BASE=Path(__file__).resolve().parent
DOMAINS=('pitch','motion')
SEEDS=range(82300,82320)
METHODS=('search','rotated','random','clock','flat','shared flat','soft','old','informed','zero')
B=1024
N=24
CUT=B*N
SIZE=B*4


def cue(rng):
    return np.linalg.qr(rng.normal(size=(6,6)))[0],rng.choice(6,2,replace=False)


def transform(rng,n,params,signed,transfer):
    mix,slots=params
    signs=rng.choice([-1,1],(n,6))
    signs[:,5]=signs[:,:5].prod(1)*(-1 if transfer else 1)
    q=quant(signs@mix+rng.normal(0,.10,(n,6)))
    w=np.zeros_like(q)
    a=signs[:,0]*signs[:,1]
    b=signs[:,2]*signs[:,3]
    if signed:
        w[:,slots[0]]=.5*(a+b)
        w[:,slots[1]]=.5*(a-b)
    else:
        w[:,slots[0]]=.5+.25*(a+b)
        w[:,slots[1]]=1-w[:,slots[0]]
    return q,w,signs


def stream(seed,domain,transfer):
    rng=np.random.default_rng(seed)
    low,high=cue(rng),cue(rng)
    rng=np.random.default_rng([seed,int(transfer),23])
    n=SIZE if transfer else CUT
    ticks=(n+5)*6+5
    lo,a,ls=transform(rng,ticks,low,False,transfer)
    hi,b,hs=transform(rng,n,high,True,transfer)
    jumps=rng.random(n+5)<1/(48 if transfer else 128)
    step=rng.integers(1,6,n+5)*jumps
    step[0]=rng.integers(6)
    phase=step.cumsum()%6
    random=rng.integers(6,size=n)
    if domain=='pitch':
        clean=rng.uniform(-np.sqrt(3),np.sqrt(3),(ticks,1))
    else:
        angle=rng.uniform(0,2*np.pi,ticks)
        clean=np.sqrt(2)*np.stack((np.cos(angle),np.sin(angle)),1)
    if transfer:
        clean*=1.5
    x=clean+rng.normal(0,.04,clean.shape)
    last=10+6*np.arange(n+5)
    end=last-phase
    def target(obs):
        hidden=apply(a[end],obs[end[:,None]-np.arange(6)])
        return apply(b,window(hidden))
    truth=target(clean)
    y=truth+rng.normal(0,.08,truth.shape)
    return dict(x=x,clean=clean,y=y,truth=truth,informed=target(x),lo=lo,hi=hi,a=a,b=b,
                last=last[5:],phase=phase[5:],random=random,ls=ls,hs=hs,end=end)


def world(seed,d):
    return stream(seed,d,False),stream(seed,DOMAINS[1-DOMAINS.index(d)],True)


def simulate(train,test,policy):
    engine=Alignment(policy)
    result={}
    for label,src in [('train',train),('test',test)]:
        engine.reset(src['x'].shape[1])
        rows=[]
        for i in range(N if label=='train' else 1):
            take=slice(i*B,(i+1)*B) if label=='train' else slice(None)
            end=src['last'][take,None]-np.arange(6)
            given=src['phase'][take] if policy=='clock' else src['random'][take] if policy=='random' else None
            r=engine.block(src['lo'][end],src['hi'][take],src['x'][end[:,:,None]-np.arange(6)],
                           src['y'][take],given,label=='train')
            h=r.pop('actual')
            if policy=='search':
                if label=='test' or i>=12:
                    r['old']=apply(old.weights(src['hi'][take]),h)
                else:
                    r['old']=np.zeros_like(r['pred'])
                if label=='train' and i==11:
                    old=deepcopy(engine.model.upper)
            if label=='train':
                r['ret']=np.rint((r['ret']+3)*10.5).astype('u1')
            rows.append(r)
        for k in rows[0]:
            v=np.stack([r[k] for r in rows]) if k in ('gain','ret','states','coef') else np.concatenate([r[k] for r in rows])
            if k=='phase':
                v=v.astype('u1')
            if k in ('pred','proposal','soft','old','flat'):
                v=v.astype('f')
            result[label+'_'+k]=v
    return result


def path(seed,d):
    return BASE/'runs'/f'{seed}_{d}.npz'


def records(train,test):
    runs=[simulate(train,test,policy) for policy in METHODS[:4]]
    out={k:np.stack([r['train_'+k] for r in runs]) for k in ['gain','ret','states']}
    out['coef']=np.stack([runs[k]['train_coef'] for k in [2,0]])
    for label,src in [('train_',train),('test_',test)]:
        out[label+'phase']=np.stack([r[label+'phase'] for r in runs],axis=1)
        out[label+'proposal']=runs[0][label+'proposal']
        out[label+'pred']=np.stack([r[label+'pred'] for r in runs]+[runs[2][label+'flat'],
            runs[0][label+'flat'],runs[0][label+'soft'],runs[0][label+'old'],
            src['informed'].astype('f'),np.zeros_like(src['y'],dtype='f')],1)
        out[label+'target']=src['y']
        out[label+'truth']=src['phase'].astype('u1')
    return out


if __name__=='__main__':
    seed=int(sys.argv[1])
    for d in DOMAINS:
        np.savez_compressed(path(seed,d),seed=seed,**records(*world(seed,d)))
