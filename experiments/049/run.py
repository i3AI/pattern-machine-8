from pathlib import Path
import importlib.util,sys
import numpy as np
from pm8.evidence import Ridge
from pm8.referral import Trials
from pm8.preview import sample,describe
from pm8.contact import predict
from pm8.modulation import Forecast,local_effect
from pm8.outcome import Outcome,combine,route

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('world48',BASE.parent/'048/run.py')
world=importlib.util.module_from_spec(spec)
spec.loader.exec_module(world)
config,physical=world.config,world.physical
CASES,T,N,Q=world.CASES,world.T,world.N,world.Q
SEEDS=range(84900,84920)
METHODS=['Fast','Across','Scalar','Matrix','Effect','Local','Broken','Raw','Home','Joint','Old']
BASIC=['Effect','Broken','Raw','Home']

def run(seeds):
    cfg=[config(s) for s in seeds]
    batch=len(seeds)
    driver=np.stack([c['driver'] for c in cfg],1)
    layout=np.stack([c['layout'] for c in cfg])
    raw=physical(seeds,driver,layout)
    ranks=np.concatenate([c['ranks'] for c in cfg],1)
    m=batch*4*N
    i=np.arange(m)
    n=m//2
    off=i//N*N
    net=Trials(np.vstack([c['first'] for c in cfg]))
    reader=Ridge(m,3)
    forecast=Forecast(n,8)
    readers={key:Outcome(n,w) for key,w in dict(Matrix=4,Effect=9,Local=1,Broken=9,Raw=9,Home=9,Joint=17).items()}
    h={k:np.zeros((n,8)) for k in BASIC}
    bias=np.zeros(n)
    mass=0.
    last=np.zeros((n,4))
    trust=np.zeros((n,2))
    out={}
    def save(k,v):out.setdefault(k,[]).append(v.copy().reshape(batch,-1,*v.shape[1:]))
    def live(v):return v.reshape(batch,2,2*N,*v.shape[1:])[:,0].reshape(n,*v.shape[1:])
    for t in range(T):
        across=forecast.predict(h['Effect'])
        inputs={k:np.column_stack([np.ones(n),v]) for k,v in h.items()}
        inputs.update(Local=np.ones((n,1)),Matrix=across,
                      Joint=np.column_stack([inputs['Home'],h['Effect']]))
        alpha=trust[:,1]/(trust[:,0]+1)
        slopes={'Fast':np.zeros_like(across),'Across':across,'Scalar':alpha[:,None]*across}
        offsets=np.tile((bias/(1+mass))[:,None],(1,len(METHODS)))
        offsets[:,0]=0
        for k,v in readers.items():
            weights=v.weights()
            slopes[k]=combine(inputs[k],weights)
            if k=='Effect' and t==160:
                locked=weights.copy()
                old_bias=offsets[:,1].copy()
        if t>=160:
            slopes['Old']=combine(inputs['Effect'],locked)
            offsets[:,-1]=old_bias
        else:
            slopes['Old']=slopes['Fast']
            offsets[:,-1]=0
        beta=np.stack([slopes[k] for k in METHODS],1)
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
        issued=live(fast)[:,None,:]+offsets[:,:,None]+beta@(live(x)-last[:,None]).swapaxes(1,2)
        # All contexts and weights are fixed before reading this block's outcomes.
        y=values[:,7:]
        error=live(y)[:,None]-issued
        save('sums',np.stack([error[:,:,:8].sum(2),(error[:,:,:8]**2).sum(2),
                              error[:,:,8:].sum(2),(error[:,:,8:]**2).sum(2)],2))
        save('examples',issued[:,:,Q])
        save('offset',offsets[:,[1,-1]])
        save('beta',beta[:,1:])
        save('trust',alpha)
        save('links',net.peers.astype('u1'))
        save('fast',fast[:,Q])
        mean,b,p,r=local_effect(x,y,fast)
        save('effect',p)
        save('rawfit',r)
        forecast.observe(live(p))
        history=live(x)-last[:,None]
        residual=error[:,0]-offsets[:,1:2]
        gram=history.swapaxes(1,2)@history
        cross=(history.swapaxes(1,2)@residual[...,None])[...,0]
        for k,v in readers.items():v.observe(inputs[k],gram,cross)
        gain=(history@across[...,None])[...,0]
        trust=.98*trust+np.column_stack([(gain**2).sum(1),(gain*residual).sum(1)])
        signals=route(p.reshape(batch,2,2,N,4),r.reshape(batch,2,2,N,4),t)
        h={k:np.column_stack([v.reshape(n,4),h[k][:,:4]]) for k,v in signals.items()}
        last=live(mean)
        mass=.98*mass+1
        bias=.98*bias+live(b)
        reader.observe(d.swapaxes(1,2),y-private)
        net.resolve(t,net.priority,a,z,y,private,d)
    data={k:np.stack(v,1) for k,v in out.items()}
    for j,s in enumerate(seeds):
        yield dict(seed=s,raw=raw[:,j],layout=layout[j],driver=driver[:,j],
                   **{k:v[j] for k,v in data.items()})


def name(seed):return BASE/'runs'/f'{seed}.npz'


def load(seed):
    with np.load(name(seed)) as z:return dict(z)


if __name__=='__main__':
    for j in (range(0,20,4) if len(sys.argv)==1 else [int(sys.argv[1])]):
        for a in run(SEEDS[j:j+4]):
            np.savez_compressed(name(a['seed']),**a)
            print(a['seed'],flush=True)
