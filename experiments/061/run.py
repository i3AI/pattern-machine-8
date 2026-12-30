import sys
from pathlib import Path
import importlib.util
import numpy as np
from pm8.substitute import Teachers,recruit
from pm8.motor import BlockFit
from pm8.requests import decide

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('old',BASE.parent/'059/run.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
D,B,G,H,J=4096,32,1024,3072,3584
ACTIONS=6
CASES=['Store','Queue']
WIDTHS=[4,32]
SEEDS=range(86100,86116)
NAMES=['Find','Given','Draw','Shift','Direct','Off','Idle','Stay','Raw','Project']
K=len(NAMES)
TIMES=[3072,3328,3583,3584,3616,3840,4095]
METRICS=['cost','effect','both']

def inputs(seed,N,c):
    rng=np.random.default_rng([seed,61,N])
    w=CASES.index(c)
    true,foil=rng.choice(N,2,replace=False)
    draw=rng.integers(N)
    order=rng.random((N+1,3)).argsort(1)
    polarity=rng.choice([-1,1],size=order.shape)
    e=np.empty((N+1,D,3),'i1')
    e[:,0]=rng.choice([-1,1],size=order.shape)
    flip=np.where(rng.random(e.shape)<.12,-1,1)
    for t in range(1,D):
        e[:,t]=e[np.arange(N+1)[:,None],t-1,order]*polarity*flip[:,t]
    e[true+1]=e[0]
    nuisance=rng.normal(size=(N+1,D,6))
    nuisance[foil+1]=nuisance[0]
    latent=np.concatenate((e,nuisance),axis=2)
    mix=rng.normal(size=(2,N+1,9,18))/np.sqrt(3)
    x=latent@mix[0]
    x[1:,J:]=latent[1:,J:]@mix[1,1:]
    x+=rng.normal(0,.15,x.shape)
    mask=rng.random(x.shape).argsort(2)<6
    gain=np.empty((N+2,D,6))
    for i in range(N+2):
        for j in (0,3):
            v=rng.permutation(3)
            gain[i,:,j:j+3]=1.5*e[i if i<=N else 0]@(
                np.eye(3)[v]*rng.choice([-1,1],(3,1))*.75+
                np.eye(3)[np.roll(v,1)]*rng.choice([-1,1],(3,1))*.25).T
    goal=rng.choice([-.7,.7],(N+2,1,6))*np.where(rng.random(gain.shape)<.9,1,-1)
    goal[:,G:]*=-1
    cmd=rng.choice([-1,1],(N+2,B,6)).astype('i1')
    eta=rng.normal(0,.05,gain.shape)
    noise=[]
    for j,k in [(w,N+1),(1-w,1)]:
        shp=(D,8,k,6)
        noise.append(rng.random(shp) if j else rng.normal(0,.13,shp))
    contacts=np.concatenate([rng.permutation(N) for _ in range((H-G)//N)])
    proj=rng.normal(0,1/6,(36,6))
    return x,mask,gain,goal,cmd,eta,noise,contacts,proj,int(true),int(foil),int(draw),w

def step(w,state,u,eps,eta):
    total=0
    for i in range(8):
        state=old.advance(w,state,u if i>=3 else 0,eps[i])
        total=total+state
    return state,total/8+eta

def translate(x,mask,m,z,contacts,proj,true,draw):
    raw=np.concatenate([x[1:,G-1:D-1],(x*mask)[1:,G:]],2)
    values=[m[1:,G:],raw,raw@proj]
    loss=[]
    ans=np.zeros((D-H,K,6))
    for i,inp in enumerate(values):
        err,fit=recruit(inp[:,:H-G],z[G:H],contacts)
        loss.append(err)
        k=err.argmin()
        pred=fit(inp[:,H-G:])
        if i==0:
            ans[:,0]=pred[k]
            ans[:,1]=pred[true]
            ans[:,2]=pred[draw]
            ans[:,3]=fit(inp[:,H-G-1:-1])[k]
            ans[:,4]=inp[k,H-G:]
        else:ans[:,7+i]=pred[k]
    ans[:,7]=m[0,H:]
    return np.array(loss),ans

def run(seed,N,c):
    x,mask,gain,goal,cmd,eta,noise,contacts,proj,true,foil,draw,w=inputs(seed,N,c)
    teach=Teachers(N+1,18,6)
    level=BlockFit(6,6)
    reader=BlockFit(6,6)
    v=np.zeros((N+1,6))
    r=np.zeros((K,6))
    last=v.copy()
    prior=r.copy()
    act=np.empty_like(gain[:-1],dtype='i1')
    u=np.empty((D,K,6),'i1')
    y,base,slope,state=[np.empty_like(u,dtype=float) for _ in range(4)]
    early=np.empty_like(gain[:-1])
    z=np.empty((D,6))
    for t in range(0,D,B):
        sl=slice(t,t+B)
        m,complete=teach.issue(x[:,sl],mask[:,sl])
        early[:,sl]=m
        z[sl]=complete[0]
        prev,actual,b=[np.empty_like(m) for _ in range(3)]
        if t<H:slope[sl]=reader.predict(m[0])[:,None]
        for i in range(B):
            k=t+i
            prev[:,i]=last
            b[:,i]=teach.level(last[:,None])[:,0]
            a=cmd[:-1,k] if t==0 else decide(m[:,i]*(goal[:-1,k]-b[:,i]),m[:,i]**2)
            act[:,k]=a
            v,last=step(w,v,gain[:-1,k]*a,noise[0][k],eta[:-1,k])
            actual[:,i]=last
        teach.observe(prev,actual,b,act[:,sl])
        if t==D-B:
            loss,msg=translate(x,mask,early,z,contacts,proj,true,draw)
            slope[H:]=reader.predict(msg)
        # Pre-loss reader actions can be processed now. Later actions wait
        # for contact fitting, with no feedback to any teacher or to R.
        if t>=H:continue
        hist=np.empty((B,6))
        for i in range(B):
            k=t+i
            if k>G:prior=np.zeros_like(prior)
            hist[i]=prior[0]
            state[k]=r
            base[k]=level.predict(prior)
            u[k]=cmd[-1,k] if t==0 else decide(slope[k]*(goal[-1,k]-base[k]),slope[k]**2)
            r,y[k]=step(1-w,r,gain[-1,k]*u[k],noise[1][k],eta[-1,k])
            prior=y[k]
        if t<G:
            full=reader.predict(z[sl])
            level.observe(hist,y[sl,0]-u[sl,0]*full)
            reader.observe(z[sl],full+u[sl,0]*(y[sl,0]-base[sl,0]-u[sl,0]*full))
    base[H:]=level.w[0]
    u[H:]=decide(slope[H:]*(goal[-1,H:,None]-base[H:]),slope[H:]**2)
    u[H:,6]=0
    for t in range(H,D):
        state[t]=r
        r,y[t]=step(1-w,r,gain[-1,t]*u[t],noise[1][t],eta[-1,t])
    plus,minus=[step(1-w,state,gain[-1,:,None]*i,noise[1].swapaxes(0,1),eta[-1,:,None])[1] for i in [1,-1]]
    mse=lambda a:(a*a).mean(2)
    idx=np.array(TIMES)
    pick=loss.argmin(1)
    src=[pick[0],true,draw,pick[0],pick[0],-1,-1,-1,pick[1],pick[2]]
    return dict(seed=seed,true=true,foil=foil,draw=draw,contacts=contacts,loss=loss,pick=pick,source=src,
         goal=goal[-1],teachers=act,action=u,y=y,cost=mse(y-goal[-1,:,None]),effect=mse(slope-(plus-minus)/2),
         both=(mse(base+slope-plus)+mse(base-slope-minus))/2,msg=msg[idx-H],base=base[idx],slope=slope[idx],
         plus=plus[idx],minus=minus[idx],state=state[idx],early=early[:,idx],previous=early[:,idx-1],
         raw=x[:,idx],mask=mask[:,idx],past=x[:,idx-1],projection=proj)
def name(seed,N,c):return BASE/'runs'/f'{seed}-{N}-{c}.npz'
def load(seed,N,c):
    with np.load(name(seed,N,c)) as a:return dict(a)

if __name__=='__main__':
    i=int(sys.argv[1])
    N,c=WIDTHS[i//2],CASES[i%2]
    for seed in SEEDS:
        np.savez_compressed(name(seed,N,c),**run(seed,N,c))
        if seed==SEEDS.start:print(N,c,'first saved',flush=True)
    print(N,c,'complete')
