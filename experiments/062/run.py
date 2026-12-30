from pathlib import Path
import sys
import importlib.util
import numpy as np
from pm8.convention import Agreement,Unconstrained
from pm8.substitute import Teachers,Bank
from pm8.requests import decide

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('handoff',BASE.parent/'061/run.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
D,B,G=4096,32,1536
CHANGES=[G,2176,2816]
CASES=['Store','Queue']
WIDTHS=[3,12]
SEEDS=range(86200,86216)
NAMES=['Align','Fixed','Free','Plain','Late','Off','Idle','Mirror']
K=len(NAMES)
TIMES=[1504,1536,1664,2176,2815,2816,2944,3456,4095]
METRICS=['cost','effect','both','power']

def inputs(seed,N,c):
    rng=np.random.default_rng([seed,62,N])
    w=CASES.index(c)
    change=np.repeat(CHANGES,N//3)[rng.permutation(N)]
    order=rng.permutation(3)
    polarity=rng.choice([-1,1],3)
    e=np.empty((D,3),'i1')
    e[0]=rng.choice([-1,1],3)
    flip=np.where(rng.random(e.shape)<.12,-1,1)
    for t in range(1,D):e[t]=e[t-1,order]*polarity*flip[t]
    latent=np.concatenate((np.broadcast_to(e,(N,D,3)),rng.normal(size=(N,D,6))),axis=2)
    mix=rng.normal(size=(2,N,9,18))/np.sqrt(3)
    x=latent@mix[0]
    axes=np.empty((2,N+1,6,3))
    for z in range(2):
        for i in range(N+1):
            for j in (0,3):
                v=rng.permutation(3)
                axes[z,i,j:j+3]=.75*np.eye(3)[v]*rng.choice([-1,1],(3,1))+.25*np.eye(3)[np.roll(v,1)]*rng.choice([-1,1],(3,1))
    gain=1.5*e@axes[0].transpose(0,2,1)
    for i,t in enumerate(change):
        x[i,t:]=latent[i,t:]@mix[1,i]
        gain[i,t:]=1.5*e[t:]@axes[1,i].T
    x+=rng.normal(0,.15,x.shape)
    mask=rng.random(x.shape).argsort(2)<6
    goal=rng.choice([-.7,.7],(N+1,1,6))*np.where(rng.random(gain.shape)<.9,1,-1)
    goal[-1,:G]=rng.choice([-.7,.7],(G,1))
    goal[-1,G:]=np.where(rng.integers(1,63,(D-G,1))&(1<<np.arange(6)),.7,-.7)
    cmd=rng.choice([-1,1],(N+1,B,6)).astype('i1')
    eta=rng.normal(0,.05,gain.shape)
    noise=[]
    for j,k in [(w,N),(1-w,1)]:
        shp=(D,8,k,6)
        noise.append(rng.random(shp) if j else rng.normal(0,.13,shp))
    return x,mask,gain,goal,cmd,eta,noise,change,axes,w

def run(seed,N,c):
    x,mask,gain,goal,cmd,eta,noise,change,axes,w=inputs(seed,N,c)
    teachers=Teachers(N,18,6)
    maps=[Agreement(N,6),Agreement(N,6),Unconstrained(N,6),None,Agreement(N,6,13)]
    level,reader=Bank(K,6,6),Bank(K,6,6)
    v=np.zeros((N,6));last=v.copy()
    r=np.zeros((K,6));prior=r.copy()
    act=np.empty((N,D,6),'i1')
    u=np.empty((D,K,6),'i1')
    src_cost=np.empty((N,D))
    y,base,slope,state,msg,full=[np.empty_like(u,dtype=float) for _ in range(6)]
    early=np.empty((N,D,6));complete=np.empty_like(early)
    coeff=np.empty((D//B,5,N,7,6))
    drives=np.repeat(gain[-1,:,None],K,axis=1)
    drives[G:,7]*=-1
    for t in range(0,D,B):
        j=slice(t,t+B)
        m,z=teachers.issue(x[:,j],mask[:,j])
        early[:,j],complete[:,j]=m,z
        for k,model in enumerate(maps):
            weights=coeff[t//B,k]
            if k==2:weights[:]=model.fit.w
            else:
                weights[:,0]=0
                weights[:,1:]=np.eye(6) if k==3 else model.q
            if model is None:
                msg[j,k]=m.mean(0)
                full[j,k]=z.mean(0)
            else:
                spoken=model.send(z)
                msg[j,k]=model.send(m).mean(0)
                full[j,k]=spoken.mean(0)
                if k!=1 or t<G:model.learn(z,spoken)
        msg[j,5:]=msg[j,0:1]
        full[j,5:]=full[j,0:1]
        if t>=G:msg[j,5:7]=0;full[j,5:7]=0
        slope[j]=reader(msg[j].swapaxes(0,1)).swapaxes(0,1)
        prev,actual,b=[np.empty_like(m) for _ in range(3)]
        hist=np.empty((K,B,6))
        for i in range(B):
            k=t+i
            prev[:,i]=last
            b[:,i]=teachers.level(last[:,None])[:,0]
            a=cmd[:-1,k] if not t else decide(m[:,i]*(goal[:-1,k]-b[:,i]),m[:,i]**2)
            act[:,k]=a
            v,last=old.step(w,v,gain[:-1,k]*a,noise[0][k],eta[:-1,k])
            actual[:,i]=last
            if k>G:prior=np.zeros_like(prior)
            hist[:,i]=prior
            state[k]=r
            base[k]=level(prior[:,None])[:,0]
            u[k]=cmd[-1,k] if not t else decide(slope[k]*(goal[-1,k]-base[k]),slope[k]**2)
            if k>=G:u[k,6]=0
            r,y[k]=old.step(1-w,r,drives[k]*u[k],noise[1][k],eta[-1,k])
            prior=y[k]
        teachers.observe(prev,actual,b,act[:,j])
        src_cost[:,j]=((actual-goal[:-1,j])**2).mean(2)
        if t<G:
            h=full[j].swapaxes(0,1)
            q=reader(h)
            action=u[j].swapaxes(0,1)
            obs=y[j].swapaxes(0,1)
            level.observe(hist,obs-action*q)
            reader.observe(h,q+action*(obs-base[j].swapaxes(0,1)-action*q))
    plus,minus=[old.step(1-w,state,drives*i,noise[1].swapaxes(0,1),eta[-1,:,None])[1] for i in [1,-1]]
    mse=lambda a:(a*a).mean(2)
    return dict(seed=seed,change=change,axes=axes,goal=goal[-1],teachers=act,sourceCost=src_cost,action=u,y=y,
         cost=mse(y-goal[-1,:,None]),effect=mse(slope-(plus-minus)/2),both=(mse(base+slope-plus)+mse(base-slope-minus))/2,
         power=mse(full),msg=msg[TIMES],full=full[TIMES],base=base[TIMES],slope=slope[TIMES],plus=plus[TIMES],
         minus=minus[TIMES],state=state[TIMES],early=early[:,TIMES],complete=complete[:,TIMES],coeff=coeff)
def name(seed,N,c):return BASE/'runs'/f'{seed}-{N}-{c}.npz'
def load(seed,N,c):
    with np.load(name(seed,N,c)) as a:return dict(a)

if __name__=='__main__':
    i=int(sys.argv[1]);N,c=WIDTHS[i//2],CASES[i%2]
    for seed in SEEDS:
        np.savez_compressed(name(seed,N,c),**run(seed,N,c))
        if seed==SEEDS.start:print(N,c,'first saved',flush=True)
    print(N,c,'complete')
