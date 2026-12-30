from pathlib import Path
import sys
import numpy as np
from pm8.evidence import Ridge
from pm8.referral import Trials,skip
from pm8.preview import sample,describe
from pm8.contact import predict
from pm8.modulation import Forecast,local_effect,messages

BASE=Path(__file__).resolve().parent
SEEDS=range(84800,84820)
CASES=['Springs','Traffic']
SIMPLE=['Self','Home','Across','One','Broken','Raw']
METHODS=['Fast','Bias','Mean',*SIMPLE,'Joint','Driver','Old']
T,N=384,12
Q=[4,32]


def config(s):
    r=np.random.default_rng([s,48,0])
    phase=r.uniform(0,2*np.pi,2)+np.vstack([np.zeros(2),r.uniform(.45,1.15,(T-1,2)).cumsum(0)])
    addr=np.tile(np.arange(N),4)
    a=skip(r.integers(N-1,size=4*N),addr[:,None])
    b=skip(r.integers(N-2,size=4*N),np.column_stack([addr,a]))
    return dict(driver=np.sin(phase),layout=np.stack([r.permutation(N) for _ in range(4)]).reshape(2,2,N),
                first=np.column_stack([a,b]),ranks=r.integers(N-3-np.arange(8),size=(T//2,4*N,8)))


def physical(seeds,driver,layout):
    batch=len(seeds)
    rng=[np.random.default_rng([s,48,1,k]) for s in seeds for k in range(2)]
    cars=np.stack([r.permutation(48)<19 for r in rng])
    sites=np.array([r.integers(48) for r in rng])
    blocked=np.arange(48)[None,:]==sites[:,None]
    pos=np.zeros((batch*2,N))
    vel=pos.copy()
    x=np.empty((T,batch*2,2,N,64),'f')
    for t in range(-8,T):
        z=driver[t].reshape(-1,1) if t>=0 else np.zeros((2*batch,1))
        coupling=.16+.09*z
        rate=np.where(blocked,.22,.66+.28*z)
        draw=np.stack([r.normal(0,.027,(64,N)) for r in rng],1)
        noise=np.stack([r.normal(0,.02,(64,N)) for r in rng],1)
        move=np.stack([r.random((64,48)) for r in rng],1)<rate
        for q in range(64):
            vel=.975*vel+coupling*(np.roll(pos,1,1)+np.roll(pos,-1,1)-2*pos)-.03*pos+draw[q]
            pos+=vel
            moving=cars&~np.roll(cars,-1,1)&move[q]
            cars=(cars&~moving)|np.roll(moving,1,1)
            if t>=0:
                x[t,:,0,:,q]=pos+noise[q]
                x[t,:,1,:,q]=(cars.reshape(-1,N,4).sum(2)-2)/2
    return np.take_along_axis(x.reshape(T,batch,2,2,N,64),layout[None,...,None],axis=4)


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
    slow={k:Forecast(n,{'Mean':0,'Driver':2,'Joint':16}.get(k,8)) for k in METHODS[2:-1]}
    h={k:np.zeros((n,8)) for k in SIMPLE}
    bias=np.zeros(n)
    mass=0
    last=np.zeros((n,4))
    out={}
    def save(k,v):out.setdefault(k,[]).append(v.copy().reshape(batch,-1,*v.shape[1:]))
    def live(v):return v.reshape(batch,2,2*N,*v.shape[1:])[:,0].reshape(n,*v.shape[1:])
    for t in range(T):
        context=dict(h,Mean=np.empty((n,0)),Joint=np.column_stack([h['Home'],h['Across']]),
                     Driver=np.repeat(np.stack([driver[t,:,0],driver[t-1,:,0] if t else np.zeros(batch)],1),2*N,0))
        slopes={k:v.predict(context[k]) for k,v in slow.items()}
        offsets=np.tile((bias/(1+mass))[:,None],(1,len(METHODS)))
        offsets[:,0]=0
        if t==128:
            old=Forecast(n,8)
            old.gram=slow['Across'].gram.copy()
            old.cross=slow['Across'].cross.copy()
            old_bias=offsets[:,1].copy()
        if t>=128:
            slopes['Old']=old.predict(h['Across'])
            offsets[:,-1]=old_bias
        else:
            slopes['Old']=np.zeros((n,4))
            offsets[:,-1]=0
        beta=np.stack([slopes.get(k,np.zeros((n,4))) for k in METHODS],1)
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
        save('beta',beta[:,2:])
        save('links',net.peers.astype('u1'))
        save('fast',fast[:,Q])
        mean,b,p,r=local_effect(x,y,fast)
        save('effect',p)
        save('rawfit',r)
        save('intercept',b)
        for v in slow.values():v.observe(live(p))
        signals=messages(p.reshape(batch,2,2,N,4),r.reshape(batch,2,2,N,4))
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
