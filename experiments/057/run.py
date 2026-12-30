import sys
import numpy as np
from pathlib import Path
from pm8.motor import BlockFit
from pm8.message import Projection
from pm8.succession import align

BASE=Path(__file__).resolve().parent
D,G,B=4096,2048,32
CASES=['Store','Queue']
WIDTHS=[4,16]
REGIMES=['Stable','Swap']
SEEDS=range(85700,85720)
NAMES=['Echo','Wrong','Fixed','Passive','Full','History','Clean','Mute','Idle','Random']
TIMES=[1536,2047,2048,2049,2080,2304,2560,3584,4095]
K=len(NAMES)


def inputs(seed,c,n):
    r=np.random.default_rng([seed,57,CASES.index(c),n])
    def mapping(a,b):
        w=np.zeros((n,n))
        perm=r.permutation(n)
        for i,q in enumerate([a,b]):
            w[np.arange(n),np.roll(perm,i)]=q*r.choice([-1,1],n)
        return w
    W,H=mapping(1,.75),mapping(.65,.45)
    cmd,goal=r.choice([-1,1],(2,D,n)).astype('i1')
    noise=r.normal(0,.13,(D,8,n)) if c=='Store' else r.random((D,8,n))
    eta=r.normal(0,.05,(D,n))
    banks=r.normal(size=(2,4*n,6*n))/np.sqrt(n)
    distraction=r.normal(size=(D,3*n))
    e=r.normal(0,.15,(D,6*n))
    basis=np.linalg.qr(r.normal(size=(6*n,n)))[0]
    return W,H,cmd,goal,noise,eta,banks,distraction,e,basis


def step(c,z,u,noise):
    if c=='Store':return .84*z+.19*u+noise
    q=np.rint(6*z+6)
    return (np.clip(q+np.where(noise<.5-.045*(q-6)+.22*u,1,-1),0,12)-6)/6


def exposure(c,cmd,W,noise,d):
    state=np.zeros_like(cmd,dtype=float)
    v=np.zeros(cmd.shape[1])
    mean=state.copy()
    u=cmd@W.T
    a=d.copy()
    for t in range(D):
        if t:a[t]=.95*a[t-1]+np.sqrt(1-.95**2)*a[t]
        state[t]=v
        for i in range(8):
            v=step(c,v,u[t] if i>=3 else 0,noise[t,i])
            mean[t]+=v/8
    return state,mean,a


def encode(x,cmd,basis):
    n=cmd.shape[1]
    echo,wrong=[BlockFit(x.shape[1],n) for _ in range(2)]
    p=basis
    mu=0
    values=np.empty((D,4,n))
    for t in range(0,D,B):
        j=slice(t,t+B)
        if t==G:frozen=echo.w.copy()
        if t and t%512==0:
            a=x[t-512:t]
            mu,q=Projection(a[:-1]).fit(a[1:],width=n)
            p=q@align((a[:-1]-mu)@q,(a[:-1]-mu)@p)
        values[j,0]=echo.predict(x[j])
        values[j,1]=wrong.predict(x[j])
        values[j,2]=values[j,0] if t<G else frozen[0]+x[j]@frozen[1:]
        values[j,3]=(x[j]-mu)@p
        echo.observe(x[j],cmd[j])
        wrong.observe(x[j],np.roll(cmd[j],-1,0))
    return values


def lag(x,i=1):
    return np.concatenate([np.zeros_like(x[:i]),x[:-i]])


def read(cmd,goal,panel,code,x,z):
    n=cmd.shape[1]
    history=np.column_stack([lag(cmd,i) for i in range(1,5)])
    paths=[lag(row) for row in code.transpose(1,0,2)]+[lag(x),x[:,:0],lag(z)]
    pred=np.empty((D,K,n))
    action=np.empty((D,K,n),dtype='i1')
    alt=np.empty_like(pred)
    for k,msg in enumerate(paths):
        features=np.column_stack([msg,history,cmd])
        net=BlockFit(features.shape[1],n)
        for t in range(0,D,B):
            j=slice(t,t+B)
            a=features[j]
            for i in ([0,7,8,9] if not k else [k]):
                v=a.copy()
                if i==7:v[:,:n]=0
                pred[j,i]=net.predict(v)
                action[j,i]=0 if i==8 else cmd[j] if i==9 else net.request(v[:,:-n],goal[j]*.7)
                v[:,-n:]=action[j,i]
                alt[j,i]=net.predict(v)
            if t<G:net.observe(a,panel[j])
    return pred,action,alt


def run(seed,c,n,r,perturb=False):
    W,H,cmd,goal,noise,eta,banks,d,e,basis=inputs(seed,c,n)
    state,z,dis=exposure(c,cmd,W,noise,d)
    mix=np.column_stack([z,dis])
    x=mix@banks[0]+e
    if r=='Swap':x[G:]=mix[G:]@banks[1]+e[G:]
    code=encode(x,cmd,basis)
    panel=z@H.T+eta
    observed=panel.copy()
    if perturb:observed[G:]+=100
    pred,act,alt=read(cmd,goal,observed,code,x,z)
    u=act@W.T
    v=state[:,None]
    out=np.zeros_like(pred)
    for i in range(8):
        v=step(c,v,0 if i<3 else u,noise[:,i,None])
        out+=v/8
    out=out@H.T+eta[:,None]
    # Keep all commands and all per-intervention losses, with full vectors at checkpoints.
    items=dict(previous=lag(x),messages=lag(code),history=np.stack([lag(cmd,i) for i in range(1,5)],1),
               prevLevel=lag(z),pred=pred,alt=alt,out=out)
    return dict(seed=seed,cmd=cmd,goal=goal,W=W,H=H,banks=banks,act=act,panel=panel,
                forecast=((pred-panel[:,None])**2).mean(2),cost=((out-.7*goal[:,None])**2).mean(2),
                twinForecast=((pred+panel[:,None])**2).mean(2),twinCost=((out+.7*goal[:,None])**2).mean(2),
                **{k:v[TIMES] for k,v in items.items()})


def name(seed,c,n,r):return BASE/'runs'/f'{seed}-{c}-{n}-{r}.npz'
def load(seed,c,n,r):
    with np.load(name(seed,c,n,r)) as a:return dict(a)


if __name__=='__main__':
    i=int(sys.argv[1])
    c,n=CASES[i//2],WIDTHS[i%2]
    for seed in SEEDS:
        for r in REGIMES:
            a=run(seed,c,n,r)
            np.savez_compressed(name(seed,c,n,r),**a)
    print(c,n,'complete')
