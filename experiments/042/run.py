"""Population-size by pre-exposure experiment, keeping prediction targets paired."""
from pathlib import Path
import hashlib
import numpy as np
from pm8.contact import Receivers,predict
from pm8.evidence import Ridge

BASE=Path(__file__).resolve().parent
SEEDS=range(84200,84220)
CASES=['Springs','Traffic']
KINDS=['Base 11','Independent 44','Independent 132','Views 44','Views 132','Informed']
SLOTS=[11,44,132,44,132,11]
AGES=[32,384]
METHODS=['Rank','First','Sum','Old','Local']
T=448
B=128
H=121
E=384
A=400
R=432
F=4


def generate(seeds,case):
    """Independent streams within the same schedule. Dense views use a separate stream of noise."""
    n=len(seeds)
    rng=[np.random.default_rng([s,42,CASES.index(case)]) for s in seeds]
    raw=np.empty((n,T,B,12,12),'f')
    extra=np.empty((n,T,B,11,12),'f')
    if case=='Springs':
        pos=np.zeros((n,12,12))
        velocity=np.zeros_like(pos)
    else:
        site=np.stack([r.integers(48,size=12) for r in rng])
        cars=np.stack([[r.permutation(48)<19 for _ in range(12)] for r in rng])
        cols=np.arange(48)
    for t in range(-4,T):
        shift=A<=t<R
        if case=='Springs':
            draws=np.stack([r.normal(0,.027,(B,12,12)) for r in rng])
            noise=np.stack([r.normal(0,.02,(B,12,12)) for r in rng])
            for q in range(B):
                velocity=.975*velocity+(.08 if shift else .19)*(np.roll(pos,1,2)+np.roll(pos,-1,2)-2*pos)-.03*pos+draws[:,q]
                pos+=velocity
                if t>=0:raw[:,t,q]=pos+noise[:,q]
        else:
            draws=np.stack([r.random((B,12,48)) for r in rng])
            rate=np.where(cols==((site+24*shift)%48)[:,:,None],.22,.90)
            for q in range(B):
                move=cars&~cars[:,:,(cols+1)%48]&(draws[:,q]<rate)
                cars=(cars&~move)|move[:,:,cols-1]
                if t>=0:raw[:,t,q]=(cars.reshape(n,12,12,4).sum(-1)-2)/2
    raw[:,A:R,:,:,[0,6]]=raw[:,A:R,:,:,[6,0]]
    for i,s in enumerate(seeds):
        r=np.random.default_rng([s,42,99])
        for t in range(T):
            extra[i,t]=raw[i,t,:,:1]+r.normal(0,.05,(B,11,12))
    return raw,extra


def config(seed):
    r=np.random.default_rng([seed,42,100])
    focal=np.r_[r.choice([0,1,5,6,7,11],2,replace=False),r.choice([2,3,4,8,9,10],2,replace=False)]
    sites=np.stack([r.permutation(np.delete(np.arange(12),v)) for v in focal])
    priority=np.stack([r.permutation(132) for _ in focal])
    return dict(seed=seed,focal=focal,sites=sites,priority=priority)


def geometry(focal,sites,t):
    p=np.arange(12)
    if A<=t<R:p[[0,6]]=[6,0]
    return p[focal],p[sites]


def forced(net,near):
    p=net.priority
    i=net.row
    order=np.argsort(-net.score[i,p],axis=1,kind='stable')
    ranked=p[i,order]
    keep=ranked[near[i,ranked]].reshape(-1,2)
    third=p[i,(~near[i,p]).argmax(axis=1)[:,None]]
    return np.column_stack([keep,third])


def collect(raw,extra,items,kind,age):
    n=len(items)
    m=n*F
    ids=np.repeat(np.arange(n),F)
    size=SLOTS[kind]
    focal,sites,p=[np.concatenate([a[k] for a in items]) for k in ('focal','sites','priority')]
    priority=p[p<size].reshape(m,size)
    net=Receivers(priority,slots=size)
    reader=Ridge(m,3)
    res={k:[] for k in ['links','lower','upper','loss','visits','coverage','focalShare']}
    visits=np.zeros((m,size),int)
    for t in range(E-age,T):
        pos,loc=geometry(focal,sites,t)
        near=np.isin((loc-pos[:,None])%12,[1,11])
        c=forced(net,near) if kind==5 else net.choose()
        ring=c//11
        site=sites[net.row,c%11]
        own=raw[ids,t,:,0,focal].astype(float)
        z=raw[ids[:,None],t,:,ring,site].astype(float)
        if kind in (3,4):
            use=ring>0
            z[use]=extra[np.broadcast_to(ids[:,None],ring.shape)[use],t,:,ring[use]-1,site[use]]
        x=np.concatenate([np.ones((m,H,1)),np.lib.stride_tricks.sliding_window_view(own,4,axis=1)[:,:H]],2)
        other=np.lib.stride_tricks.sliding_window_view(z,4,axis=2)[:,:,:H]
        co=net.weights(c)
        local,delta=predict(x,other,*co)
        d=delta.swapaxes(1,2)
        w=reader.issue()
        if t==E:old=w.copy()
        rank=local+(d@w[...,None])[...,0]
        frozen=rank if t<E else local+(d@old[...,None])[...,0]
        pred=np.stack([rank,local+delta[:,0],local+delta.sum(1),frozen,local],axis=1)
        target=own[:,7:]
        res['links'].append(c.astype('uint8'))
        res['lower'].append(np.column_stack([co[0],co[1].reshape(m,-1)]))
        res['upper'].append(w)
        res['loss'].append(((pred-target[:,None])**2).sum(2))
        res['visits'].append(visits[net.row,c].astype('uint16'))
        same=np.ones_like(c,bool) if kind in (3,4) else ring==0
        offsets=(loc[net.row,c%11]-pos[:,None])%12
        res['coverage'].append(sum(((offsets==a)&same).any(1).astype(float) for a in (1,11))/2)
        res['focalShare'].append(same.mean(1))
        visits[net.row,c]+=1
        reader.observe(d,target-local)
        net.resolve(t,c,x,other,target,local,delta)
    return {k:np.stack(v,1).reshape(n,F,age+64,*v[0].shape[1:]) for k,v in res.items()}


def name(seed,case):
    return BASE/'runs'/f'{seed}_{case}.npz'


def load(seed,case):
    with np.load(name(seed,case)) as z:return dict(z)


def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()


def run(seeds,case):
    items=[config(s) for s in seeds]
    raw,extra=generate(seeds,case)
    for i,a in enumerate(items):
        a.update(case=case,rawHash=digest(raw[i]),extraHash=digest(extra[i]),raw=raw[i,:,:,0])
    for age in AGES:
        for kind in range(len(KINDS)):
            values=collect(raw,extra,items,kind,age)
            for i,a in enumerate(items):
                for key,x in values.items():a[f'{age}_{kind}_{key}']=x[i]
        print(case,seeds[0],age,flush=True)
    return items


if __name__=='__main__':
    for case in CASES:
        for j in range(0,len(SEEDS),5):
            for a in run(SEEDS[j:j+5],case):
                np.savez_compressed(name(a['seed'],case),**a)
