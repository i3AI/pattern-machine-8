import sys
from pathlib import Path
import numpy as np
from pm8.expectations import Expectation
from pm8.motor import BlockFit
from pm8.requests import decide

BASE=Path(__file__).resolve().parent
D,B,G=4096,32,2048
CASES=['Store','Queue']
ROLES=['Sender','Receiver']
WIDTHS=[3,9]
REGIMES=['Same','Change']
SEEDS=range(85900,85920)
NAMES=['Correct','Add','Flat','Now','Prior','Wrong','Old','Full','Direct','Idle','Random']
TIMES=[511,1536,2047,2048,2080,2304,3072,3584,4095]
K=len(NAMES)


def inputs(seed,d):
    rng=np.random.default_rng([seed,59,d])
    n,p=2*d,6*d
    order=rng.permutation(d)
    signs=rng.choice([-1,1],d)
    init=rng.choice([-1,1],d)
    flip=np.where(rng.random((D,d))<.12,-1,1)
    axes=np.zeros((2,n,d))
    for w in range(2):
        for j in range(2):
            v=rng.permutation(d)
            for i,q in enumerate([.75,.25]):
                axes[w,j*d+np.arange(d),np.roll(v,i)]=q*rng.choice([-1,1],d)
    mix=rng.normal(size=(2,3*d,p))/np.sqrt(d)
    distraction=rng.normal(size=(2,D,2*d))
    noise=rng.normal(0,.15,(2,D,p))
    mask=rng.random((2,D,p)).argsort(2)<2*d
    cmd,goal=rng.choice([-1,1],(2,2,D,n)).astype('i1')
    eps=np.stack([rng.normal(0,.13,(D,8,n)),rng.random((D,8,n))])
    eta=rng.normal(0,.05,(2,D,n))
    return order,signs,init,flip,axes,mix,distraction,noise,mask,cmd,goal,eps,eta


def advance(w,v,u,noise):
    if w==0:return .84*v+.19*u+noise
    q=np.rint(v*6+6)
    return (np.clip(q+np.where(noise<.5-.045*(q-6)+.22*u,1,-1),0,12)-6)/6


def trajectory(w,u,eps,eta):
    state=np.zeros((D+1,u.shape[1]))
    y=eta.copy()
    for t in range(D):
        v=state[t]
        for i in range(8):
            v=advance(w,v,0 if i<3 else u[t],eps[t,i])
            y[t]+=v/8
        state[t+1]=v
    return state[:-1],y


def predict(x,mask,cmd,y,perturb=False):
    n,p=cmd.shape[-1],x.shape[-1]
    obs=y.copy()
    if perturb:obs[1,G:]+=100
    prev=np.zeros_like(y)
    prev[:,1:]=obs[:,:-1]
    prev[1,G+1:]=0
    before=np.zeros_like(x)
    before[1:]=x[:-1]
    source=Expectation(p,n)
    reader=BlockFit(n,n)
    direct=[BlockFit(2*p,n) for _ in ROLES]
    history=[BlockFit(n,n) for _ in ROLES]
    slopes=np.empty((2,D,K,n))
    b=np.empty_like(y)
    z=np.empty((D,n))
    expected=np.empty_like(x)
    for t in range(0,D,B):
        if t==G:source.freeze_copy()
        j=slice(t,t+B)
        msgs,record=source.block(x[j],mask[j])
        z[j]=msgs[:,7]
        expected[j]=record[-1]
        raw=np.column_stack([before[j],x[j]*mask[j]])
        slopes[0,j,:8]=msgs
        slopes[1,j,:8]=reader.predict(msgs)
        for w in range(2):
            b[w,j]=history[w].predict(prev[w,j])
            slopes[w,j,8]=direct[w].predict(raw)
            slopes[w,j,9:]=slopes[w,j,:1]
            if w==1 and t>=G:continue
            signed=cmd[w,j]*(obs[w,j]-b[w,j])
            history[w].observe(prev[w,j],obs[w,j])
            direct[w].observe(raw,signed)
            if w==0:source.learn(record,signed)
            else:reader.observe(z[j],signed)
    return b,slopes,z,expected,prev


def run(seed,d,c,r,perturb=False):
    order,signs,init,flip,axes,mix,dis,noise,mask,cmd,goal,eps,eta=inputs(seed,d)
    event=np.empty_like(flip)
    event[0]=init
    for t in range(1,D):
        event[t]=event[t-1,order]*signs*flip[t]*(-1 if t>=G and r=='Change' else 1)
    sender=CASES.index(c)
    worlds=[sender,1-sender]
    x=np.column_stack([event,dis[sender]])@mix[sender]+noise[sender]
    rate=1.5*event@axes.transpose(0,2,1)
    state,y=map(np.stack,zip(*(trajectory(w,cmd[w]*rate[w],eps[w],eta[w]) for w in worlds)))
    cmd,goal=cmd[worlds],goal[worlds]
    b,s,z,expected,prev=predict(x,mask[sender],cmd,y,perturb)
    act=decide((goal*.7-b)[:,:,None]*s,s*s)
    act[:,:,9]=0
    act[:,:,10]=cmd
    out=np.empty_like(s)
    for j,w in enumerate(worlds):
        u=act[j]*rate[w,:,None]
        v=state[j,:,None]
        a=0
        for i in range(8):
            v=advance(w,v,0 if i<3 else u,eps[w,:,i,None])
            a=a+v/8
        out[j]=a+eta[w,:,None]
    pred=b[:,:,None]+s*cmd[:,:,None]
    alt=b[:,:,None]+s*act
    return dict(seed=seed,order=order,signs=signs,event=event.astype('i1'),axes=axes,mix=mix[sender],
                mask=mask[sender],cmd=cmd,goal=goal,act=act,y=y,
                forecast=((pred-y[:,:,None])**2).mean(3),cost=((out-.7*goal[:,:,None])**2).mean(3),
                x=x[TIMES],expected=expected[TIMES],z=z[TIMES],base=b[:,TIMES],previous=prev[:,TIMES],
                slope=s[:,TIMES],pred=pred[:,TIMES],alt=alt[:,TIMES],out=out[:,TIMES])


def name(seed,d,c,r):return BASE/'runs'/f'{seed}-{d}-{c}-{r}.npz'
def load(seed,d,c,r):
    with np.load(name(seed,d,c,r)) as a:return dict(a)


if __name__=='__main__':
    i=int(sys.argv[1])
    d,c=WIDTHS[i//2],CASES[i%2]
    for seed in SEEDS:
        for r in REGIMES:np.savez_compressed(name(seed,d,c,r),**run(seed,d,c,r))
    print(d,c,'complete')
