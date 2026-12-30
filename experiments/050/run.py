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
SEEDS=range(85000,85020)
BANK=['Pair1','Pair4','Pair12','Plain','Random','Learned']
METHODS=['Fast','Private','Pool','Constant',*BANK,'Told','Fixed']

def run(seeds):
    batch=len(seeds)
    sims=[v for s in seeds for v in (s,s+10000)]
    cfg=[config(s) for s in sims]
    driver=np.stack([c['driver'][:,0] for c in cfg[::2]],1)[...,None]*[1,-1,1,-1]
    driver[160:256,:,2:]*=-1
    layout=np.stack([c['layout'] for c in cfg])
    raw=physical(sims,driver.reshape(T,-1,2),layout).reshape(T,batch,4,2,N,64)
    ranks=np.concatenate([c['ranks'] for c in cfg],1)
    m=batch*8*N
    i=np.arange(m)
    g=batch*2
    n=2*N
    off=i//N*N
    net=Trials(np.vstack([c['first'] for c in cfg]))
    reader=Ridge(m,3)
    local=Outcome(g*n,9)
    idx=np.arange(n)
    group=idx//N==np.arange(2)[:,None]
    initial=np.vstack([[r.permutation(n)//N for _ in CASES] for r in [np.random.default_rng([s,50]) for s in seeds]])
    shuffled=initial[:,None]==np.arange(2)[None,:,None]
    full=np.ones((g,1,n),bool)
    masks={f'Pair{k}':np.tile(group&(idx%N<k),(g,1,1)) for k in [1,4,12]}
    masks.update(Pool=full,Constant=full,Random=shuffled,Learned=shuffled,Plain=masks['Pair12'])
    shared={k:Shared(v,1 if k in ('Constant','Plain') else 9) for k,v in masks.items()}
    assign=Choice(initial)
    test={k:Choice(np.zeros((g,n),int)) for k in BANK}
    h=np.zeros((g,9))
    h[:,0]=1
    last=np.zeros((m,4))
    bias=np.zeros(m)
    mass=0.
    out={}
    def save(k,v):out.setdefault(k,[]).append(v.copy().reshape(batch,-1,*v.shape[1:]))
    def split(v):
        return v.reshape(batch,2,2,2,N,*v.shape[1:]).transpose(1,0,3,2,4,*range(5,4+v.ndim)).reshape(2,g,n,*v.shape[1:])
    for t in range(T):
        active=np.broadcast_to((idx<N)|(t>=96),(g,n))
        hloc=np.repeat(h,n,axis=0)
        w={k:bank.issue(h) for k,bank in shared.items()}
        member=assign.select()
        shared['Learned'].mask=member[:,None]==np.arange(2)[None,:,None]
        select={k:v.select() for k,v in test.items()}
        if t<=159:fixed=select['Learned']
        select.update(Told=np.broadcast_to((idx//N)^int(160<=t<256),(g,n)),Fixed=fixed)
        slopes=dict(Private=combine(hloc,local.weights()).reshape(g,n,4))
        for k in ['Pool','Constant']:slopes[k]=np.broadcast_to(w[k],(g,n,4))
        for k,a in select.items():
            key={'Told':'Pair12','Fixed':'Learned'}.get(k,k)
            slopes[k]=w[key][np.arange(g)[:,None],a]
        beta=np.stack([slopes[k] for k in METHODS[1:]],2)*active[:,:,None,None]
        b=bias/(mass+1)
        offsets=split(b)[1]*active
        save('membership',member.astype('u1'))
        save('choice',np.stack(list(select.values()),2).astype('u1'))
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
        issued=np.repeat(split(fast)[1][:,:,None],len(METHODS),axis=2)
        issued[:,:,1:]+=offsets[:,:,None,None]+beta@split(X)[1].swapaxes(-1,-2)
        y=values[:,7:]
        error=split(y)[1][:,:,None]-issued
        save('sums',np.stack([error[:,:,:,:8].sum(3),(error[:,:,:,:8]**2).sum(3),
                              error[:,:,:,8:].sum(3),(error[:,:,:,8:]**2).sum(3)],3))
        save('examples',issued[:,:,:,Q])
        save('links',net.peers.astype('u1'))
        save('fast',fast[:,Q])
        mean,res,p,_=local_effect(x,y,fast)
        save('effect',p)
        gram=split(X.swapaxes(1,2)@X)
        cross=split((X.swapaxes(1,2)@(y-fast-b[:,None])[...,None])[...,0])
        for k,v in shared.items():v.observe(gram[0],cross[0])
        assign.observe(w['Learned'],gram[0],cross[0],1.)
        for k,v in test.items():v.observe(w[k],gram[1],cross[1],active)
        local.observe(hloc,(gram[1]*active[:,:,None,None]).reshape(-1,4,4),
                      (cross[1]*active[:,:,None]).reshape(-1,4))
        h[:,5:]=h[:,1:5]
        h[:,1:5]=p.reshape(batch,4,2,N,4)[:,0,::-1].mean(2).reshape(g,4)
        last=mean
        mass=.98*mass+1
        bias=.98*bias+res
        reader.observe(d.swapaxes(1,2),y-private)
        net.resolve(t,net.priority,a,z,y,private,d)
    data={k:np.stack(v,1) for k,v in out.items()}
    for j,s in enumerate(seeds):
        yield dict(seed=s,raw=raw[:,j],layout=layout.reshape(batch,4,2,N)[j],driver=driver[:,j],
                   **{k:v[j] for k,v in data.items()})
def name(seed):return BASE/'runs'/f'{seed}.npz'


def load(seed):
    with np.load(name(seed)) as z:return dict(z)


if __name__=='__main__':
    for j in (range(0,20,4) if len(sys.argv)==1 else [int(sys.argv[1])]):
        for a in run(SEEDS[j:j+4]):
            np.savez_compressed(name(a['seed']),**a)
            print(a['seed'],flush=True)
