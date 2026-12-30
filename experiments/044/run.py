"""Two learning rates, the fast receiver of 043 and a slower predictor of trial gain."""
import copy
import importlib.util
from pathlib import Path
import numpy as np
from pm8.contact import predict
from pm8.evidence import Ridge
from pm8.referral import Trials,skip
from pm8.preview import describe,sample,select

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('world42',BASE.parent/'042/run.py')
world=importlib.util.module_from_spec(spec)
spec.loader.exec_module(world)
SEEDS=range(84400,84420)
CASES=world.CASES
METHODS={'old':['Draw','Live','Similar','History','Group'],
         'new':['Draw','Fresh','Similar','Inherit','Across']}
T=160
N=72
H=121
Q=57
CUT=96


def setup(seed):
    r=np.random.default_rng([seed,44])
    pos=np.tile(r.permutation(N),(T,1))
    pos[96:128]=r.permutation(N)
    own=np.arange(N)
    def initial():
        a=skip(r.integers(N-1,size=N),own[:,None])
        b=skip(r.integers(N-2,size=N),np.column_stack([own,a]))
        return np.column_stack([a,b])
    return dict(mapping=pos,old=initial(),new=initial(),
                ranks=r.integers(N-3-np.arange(8),size=(T//2,N,8)))


def initial(first):
    m=len(first)
    return Trials(first),Ridge(m,3),Ridge(m,18),np.zeros((m,N))


def branch(raw,pos,ranks,state,method,begin,end,frozen=None):
    net,reader,slow,history=state
    m=len(history)
    i=np.arange(m)
    own=i%N
    start=i-own
    rec={k:[] for k in ['links','loss','gain','sample','private','local','choice']}
    if method in ('Fresh','Live') or begin==0:rec['weights']=[]
    for t in range(begin,end):
        if t%2==0:
            if t!=begin:net.promote()
            offers=sample(own,net.peers[:,:2],ranks[t//2])
            absolute=start[:,None]+offers
            if t:
                prev=raw[t-1,:,-32:].astype(float)
                features=describe(prev,prev[absolute])
            else:features=np.zeros((m,8,18))
            weights=slow.issue() if frozen is None else frozen
            position=np.column_stack([pos[t],pos[t,absolute]]) if method=='Group' else None
            choice=select(method,features,offers,position,history,weights)
            chosen=offers[i,choice]
            net.peers[:,2]=chosen
            feat=features[i,choice]
            rec['choice'].append(choice.astype('u1'))
            rec['links'].append(net.peers.astype('u1'))
            if 'weights' in rec:rec['weights'].append(weights)
        v=raw[t].astype(float)
        windows=np.lib.stride_tricks.sliding_window_view(v,4,axis=1)[:,:H]
        x=np.concatenate([np.ones((m,H,1)),windows],axis=2)
        z=windows[start[:,None]+net.peers]
        y=v[:,7:]
        local,change=predict(x,z,*net.weights(net.priority))
        d=change.swapaxes(1,2)
        pred=local+(d@reader.issue()[...,None])[...,0]
        err=y-local
        gain=(change*(2*err[:,None]-change)).mean(-1)
        for k,value in [('gain',gain),('private',(err**2).sum(1)),('loss',((pred-y)**2).sum(1)),
                        ('local',local[:,Q]),('sample',pred[:,Q])]:
            rec[k].append(value)
        reader.observe(d,err)
        net.resolve(t,net.priority,x,z,y,local,change)
        if t%2:
            if 'weights' in rec:slow.observe(feat[:,None],gain[:,2:3])
            if method=='History' or begin==0:
                history*=.8
                history[i,chosen]+=gain[:,2]
    return {k:np.stack(v) for k,v in rec.items()}


def generate(seeds,case):
    raw,extra=world.generate(seeds,case)
    physical=raw[:,:T,:,:6].reshape(len(seeds),T,128,N).swapaxes(-1,-2)
    settings=[setup(s) for s in seeds]
    pos=np.concatenate([a['mapping'] for a in settings],axis=1)
    obs=physical[np.arange(len(seeds))[:,None,None],np.arange(T)[None,:,None],
                 pos.reshape(T,-1,N).transpose(1,0,2)].transpose(1,0,2,3).reshape(T,-1,128)
    return obs,pos,np.concatenate([a['ranks'] for a in settings],axis=1),settings


def run(seeds):
    train={}
    for case in CASES:
        raw,pos,ranks,cfg=generate(seeds,case)
        old=initial(np.vstack([a['old'] for a in cfg]))
        new=initial(np.vstack([a['new'] for a in cfg]))
        rec=branch(raw,pos,ranks,old,'Draw',0,CUT)
        old[0].promote()
        train[case]=raw,pos,ranks,old,new,rec,old[2].issue()
    for case in CASES:
        raw,pos,ranks,old,new,pre,w=train[case]
        other=train[CASES[1-CASES.index(case)]][-1]
        data=dict(raw=raw,mapping=pos.astype('u1'),transfer=w[None],across=other[None])
        data.update({'practice_'+k:v for k,v in pre.items()})
        for cohort,state in [('old',old),('new',new)]:
            for method in METHODS[cohort]:
                f={'Inherit':w,'Across':other}.get(method)
                out=branch(raw,pos,ranks,copy.deepcopy(state),method,CUT,T,f)
                for k,v in out.items():
                    name=cohort+'_'+('' if k in ('local','private') else method+'_')+k
                    if name in data:np.testing.assert_array_equal(data[name],v)
                    else:data[name]=v
            print(seeds[0],case,cohort,flush=True)
        for j,seed in enumerate(seeds):
            yield dict(seed=seed,case=case,**{k:v[:,j*N:(j+1)*N] for k,v in data.items()})


def name(seed,case):
    return BASE/'runs'/f'{seed}_{case}.npz'


def load(seed,case):
    with np.load(name(seed,case)) as z:return dict(z)


if __name__=='__main__':
    for j in range(0,len(SEEDS),4):
        for a in run(SEEDS[j:j+4]):
            np.savez_compressed(name(a['seed'],a['case']),**a)
