"""A live counterfactual credit test on the three-contact learner."""
from pathlib import Path
import copy,sys
import numpy as np
from pm8.evidence import Ridge
from pm8.preview import sample,describe
from pm8.referral import Trials,skip
from pm8.convention import evaluate

BASE=Path(__file__).resolve().parent
SEEDS=range(84500,84520)
CASES=['Springs','Traffic']
N=36
CONDITIONS=['Quiet','Sensor','World','Both']
METHODS=['Direct','Own','Shared','Remote','Shuffle','Fixed','Informed']
T=128
Q=[17,57]
S=96
R=112


def settings(seed):
    r=np.random.default_rng([seed,45])
    layout=r.permutation(N)
    mask=np.zeros(N,bool)
    for j in range(3):mask[r.choice(np.where(layout//12==j)[0],2,replace=False)]=True
    i=np.arange(N)
    a=skip(r.integers(N-1,size=N),i[:,None])
    b=skip(r.integers(N-2,size=N),np.column_stack([i,a]))
    return dict(layout=layout,mask=mask,first=np.column_stack([a,b]),
                ranks=r.integers(N-3-np.arange(8),size=(T//2,N,8)),
                donor=np.stack([r.permutation(N) for _ in range(T)]))


def physical(seeds,case,change):
    n=len(seeds)
    rng=[np.random.default_rng([s,45,CASES.index(case),1]) for s in seeds]
    raw=np.empty((T,n,128,3,12),'f')
    if case=='Springs':
        pos=np.zeros((n,3,12))
        vel=np.zeros_like(pos)
    else:
        sites=np.stack([r.integers(48,size=3) for r in rng])
        cars=np.stack([[r.permutation(48)<19 for _ in range(3)] for r in rng])
        rate=np.where(np.arange(48)==sites[:,:,None],.22,.90)
    for t in range(-4,T):
        shift=change and S<=t<R
        if case=='Springs':
            draws=np.stack([r.normal(0,.027,(128,3,12)) for r in rng])
            noise=np.stack([r.normal(0,.02,(128,3,12)) for r in rng])
            for q in range(128):
                vel=.975*vel+(.08 if shift else .19)*(np.roll(pos,1,2)+np.roll(pos,-1,2)-2*pos)-.03*pos+draws[:,q]
                pos+=vel
                if t>=0:raw[t,:,q]=pos+noise[:,q]
        else:
            draws=np.stack([r.random((128,3,48)) for r in rng])
            step=-1 if shift else 1
            for q in range(128):
                move=cars&~np.roll(cars,-step,axis=2)&(draws[:,q]<rate)
                cars=(cars&~move)|np.roll(move,step,axis=2)
                if t>=0:raw[t,:,q]=(cars.reshape(n,3,12,4).sum(-1)-2)/2
    return raw.reshape(T,n,128,N).transpose(0,1,3,2)


def generate(seeds,case):
    cfg=[settings(s) for s in seeds]
    layout=np.stack([a['layout'] for a in cfg])
    def get(change):
        x=physical(seeds,case,change)
        return np.take_along_axis(x,layout[None,:,:,None],axis=2).reshape(T,-1,128)
    raw=get(False)
    alt=get(True)
    np.testing.assert_array_equal(raw[:S],alt[:S])
    m=len(seeds)*N
    truth=np.ones((T,m),dtype=np.int8)
    truth[S:R,np.concatenate([a['mask'] for a in cfg])]=-1
    return cfg,raw,alt,truth


def part(cfg,raw,truth,state,b,e,method):
    net,reader,sign=state
    i=np.arange(len(sign))
    start=i-i%N
    ranks=np.concatenate([a['ranks'] for a in cfg],axis=1)
    donor=np.hstack([a['donor'] for a in cfg])+start
    out={k:[] for k in ['links','sign','personal','incoming','loss','sample']}
    for t in range(b,e):
        if t%2==0:
            if t:net.promote()
            offers=sample(i%N,net.peers[:,:2],ranks[t//2])
            if t:
                prev=raw[t-1,:,-32:].astype(float)
                feats=describe(prev,prev[start[:,None]+offers])
                slot=feats[:,:,9:].max(2).argmax(1)
                net.peers[:,2]=offers[i,slot]
            else:net.peers[:,2]=offers[:,0]
        addr=start[:,None]+net.peers
        v=raw[t].astype(float)
        if method=='Informed':sign=truth[t].copy()
        post,personal,incoming,pred,local,delta,x,z=evaluate(net,reader,addr,v,sign,method,truth[t],donor[t])
        y=v[:,7:]
        sq=(pred-y)**2
        loss=np.column_stack([sq[:,:29].sum(1),sq[:,29:].sum(1),((local-y)**2).sum(1)])
        for k,value in [('links',net.peers.astype('u1')),('sign',post.astype('i1')),('personal',personal),
                        ('incoming',incoming),('loss',loss),('sample',np.column_stack([pred[:,Q],local[:,Q]]))]:
            out[k].append(value)
        if method!='Fixed':reader.observe(delta.swapaxes(1,2),y-local)
        # resolve learns private moments from x,y and scores contacts using raw issued errors.
        # Re-express both issued residual and corrections in final coordinates for score invariance.
        net.resolve(t,net.priority,x,z,y*post[:,None],local*post[:,None],delta*post[:,None,None])
        sign=post
    return (net,reader,sign),{k:np.stack(v) for k,v in out.items()}


def run(seeds,case):
    cfg,raw,alt,truth=generate(seeds,case)
    m=len(seeds)*N
    initial=Trials(np.vstack([a['first'] for a in cfg])),Ridge(m,3),np.ones(m,'i1')
    clean=np.ones_like(truth)
    warm,pre=part(cfg,raw,clean,initial,0,80,'Direct')
    data=dict(raw=raw,world=alt[S:],truth=truth)
    data.update({'pre_'+k:v for k,v in pre.items()})
    for method in METHODS:
        state,pre=part(cfg,raw,clean,copy.deepcopy(warm),80,S,method)
        data.update({method+'_'+k:v for k,v in pre.items()})
        for j,condition in enumerate(CONDITIONS):
            sensor=j%2==1
            tr=truth if sensor else clean
            obs=alt if j>=2 else raw
            if sensor:obs=obs*tr[:,:,None]
            _,rec=part(cfg,obs,tr,copy.deepcopy(state),S,T,method)
            data.update({condition+'_'+method+'_'+k:v for k,v in rec.items()})
        print(case,seeds[0],method,flush=True)
    for j,s in enumerate(seeds):
        yield dict(seed=s,case=case,**{k:v[:,j*N:(j+1)*N] for k,v in data.items()})


def name(seed,case):return BASE/'runs'/f'{seed}_{case}.npz'


def load(seed,case):
    with np.load(name(seed,case)) as z:return dict(z)


if __name__=='__main__':
    for case in ([sys.argv[1]] if len(sys.argv)>1 else CASES):
        for j in range(0,len(SEEDS),4):
            for a in run(SEEDS[j:j+4],case):
                np.savez_compressed(name(a['seed'],case),**a)
