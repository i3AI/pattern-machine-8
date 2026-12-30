from pathlib import Path
import importlib.util,sys
import numpy as np
from pm8.evidence import Ridge
from pm8.referral import Trials
from pm8.preview import sample,describe
from pm8.contact import predict
from pm8.modulation import local_effect
from pm8.outcome import Outcome,combine
from pm8.shared import Shared,Choice

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('world48',BASE.parent/'048/run.py')
world=importlib.util.module_from_spec(spec)
spec.loader.exec_module(world)
config,physical=world.config,world.physical
CASES,T,N,Q=world.CASES,world.T,world.N,world.Q
from pm8.shared import Supported

SEEDS=range(85100,85120)
PATHS=['Return','Delay']
BANK=['Live','Support','Frozen']
PROBES=['Probe'+k for k in BANK]
METHODS=['Fast','Private','Pool','Plain','Random',*BANK,*PROBES]


def run(seeds):
    batch=len(seeds)
    sims=np.repeat(seeds,2).tolist()
    cfg=[config(s) for s in sims]
    z0=np.stack([c['driver'][:,0] for c in cfg],1)
    driver=z0[...,None]*[1,-1]
    driver[160:256,:,1]=z0[160:256]
    driver[256:,1::2,1]=z0[254:-2,1::2]
    layout=np.stack([c['layout'] for c in cfg])
    raw=physical(sims,driver,layout)
    ranks=np.concatenate([c['ranks'] for c in cfg],1)
    m=batch*8*N
    i=np.arange(m)
    g=batch*4
    n=2*N
    off=i//N*N
    net=Trials(np.vstack([c['first'] for c in cfg]))
    reader=Ridge(m,3)
    local=Outcome(m,9)
    initial=np.vstack([[r.permutation(n)//N for _ in CASES] for r in [np.random.default_rng([s,51]) for s in sims]])
    shuffle=initial[:,None]==np.arange(2)[None,:,None]
    full=np.ones((g,1,n),bool)
    shared=dict(Pool=Shared(full),Plain=Shared(full,1),Random=Shared(shuffle),
                Live=Shared(shuffle),Support=Supported(shuffle))
    choices={k:Choice(initial) for k in BANK}
    visits={k:np.zeros_like(initial) for k in BANK}
    lock={}
    h=np.zeros((g,9))
    h[:,0]=1
    last=np.zeros((m,4))
    bias=np.zeros(m)
    mass=0.
    out={}
    def save(k,v):out.setdefault(k,[]).append(v.copy().reshape(batch,2,-1,*v.shape[1:]))
    domain_idx=i.reshape(batch*2,2,2,N).swapaxes(1,2).reshape(g,n)
    def split(v):return v[domain_idx]
    def read(w):return combine(np.repeat(h,2,axis=0),w).reshape(g,2,4)
    for t in range(T):
        hloc=np.repeat(h,n,axis=0)
        if t==160:frozen=shared['Live'].fit.weights().copy()
        if t==256:
            for k in BANK:lock[k]=frozen if k=='Frozen' else shared[k].fit.weights().copy()
        w={k:v.issue(h) for k,v in shared.items()}
        w['Frozen']=w['Live'] if t<160 else read(frozen)
        select={k:v.select() for k,v in choices.items()}
        if 128<=t<160:
            for k in BANK:visits[k]+=select[k]
        for k in ['Live','Support']:shared[k].mask=select[k][:,None]==np.arange(2)[None,:,None]
        slopes=dict(Private=combine(hloc,local.weights()).reshape(g,n,4))
        for k in ['Pool','Plain']:slopes[k]=np.broadcast_to(w[k],(g,n,4))
        for k,v in dict(Random=initial,**select).items():
            slopes[k]=w[k][np.arange(g)[:,None],v]
        for k in BANK:
            key='Probe'+k
            select[key]=np.where(visits[k]==16,initial,visits[k]>16) if t>=256 else np.zeros_like(initial)
            slopes[key]=read(lock[k])[np.arange(g)[:,None],select[key]] if t>=256 else np.zeros((g,n,4))
        beta=np.stack([slopes[k] for k in METHODS[1:]],2)
        b=bias/(mass+1)
        offsets=split(b)
        save('choice',np.stack([initial,*select.values()],2).astype('u1'))
        save('bank',np.stack([w[k] for k in BANK],1))
        save('beta',beta)
        save('offset',offsets)
        save('message',h)
        if t%2==0:
            if t:net.promote()
            opts=sample(i%N,net.peers[:,:2],ranks[t//2])
            if t:
                prev=raw[t-1].reshape(m,64)[:,-32:].astype(float)
                f=describe(prev,prev[off[:,None]+opts])
                net.peers[:,2]=opts[i,f[:,:,9:].max(2).argmax(1)]
            else:net.peers[:,2]=opts[:,0]
        addr=off[:,None]+net.peers
        values=raw[t].reshape(m,64).astype(float)
        x=np.lib.stride_tricks.sliding_window_view(values,4,axis=1)[:,:57]
        a=np.concatenate([np.ones((m,57,1)),x],2)
        z=x[addr]
        private,d=predict(a,z,*net.weights(net.priority))
        fast=private+(d.swapaxes(1,2)@reader.issue()[...,None])[...,0]
        X=x-last[:,None]
        issued=np.repeat(split(fast)[:,:,None],len(METHODS),axis=2)
        issued[:,:,1:]+=offsets[:,:,None,None]+beta@split(X).swapaxes(-1,-2)
        if t<256:issued[:,:,-3:]=issued[:,:,:1]
        y=values[:,7:]
        error=split(y)[:,:,None]-issued
        save('sums',np.stack([error[:,:,:,:8].sum(3),(error[:,:,:,:8]**2).sum(3),
                              error[:,:,:,8:].sum(3),(error[:,:,:,8:]**2).sum(3)],3))
        save('examples',issued[:,:,:,Q])
        save('links',net.peers.astype('u1'))
        save('fast',fast[:,Q])
        mean,res,p,_=local_effect(x,y,fast)
        save('effect',p)
        gram=split(X.swapaxes(1,2)@X)
        cross=split((X.swapaxes(1,2)@(y-fast-b[:,None])[...,None])[...,0])
        for v in shared.values():v.observe(gram,cross)
        for k,v in choices.items():v.observe(w[k],gram,cross,1.)
        local.observe(hloc,gram.reshape(-1,4,4),cross.reshape(-1,4))
        h[:,5:]=h[:,1:5]
        h[:,1:5]=p.reshape(batch*2,2,2,N,4)[:,0,::-1].mean(2).reshape(g,4)
        last=mean
        mass=.98*mass+1
        bias=.98*bias+res
        reader.observe(d.swapaxes(1,2),y-private)
        net.resolve(t,net.priority,a,z,y,private,d)
    data={k:np.stack(v,1) for k,v in out.items()}
    for j,s in enumerate(seeds):
        pair=slice(j*2,j*2+2)
        yield dict(seed=s,raw=raw[:,pair],layout=layout[pair],driver=driver[:,pair],
                   **{k:v[j] for k,v in data.items()})

def name(seed):return BASE/'runs'/f'{seed}.npz'


def load(seed):
    with np.load(name(seed)) as z:return dict(z)


if __name__=='__main__':
    for j in (range(0,20,4) if len(sys.argv)==1 else [int(sys.argv[1])]):
        for a in run(SEEDS[j:j+4]):
            np.savez_compressed(name(a['seed']),**a)
            print(a['seed'],flush=True)
