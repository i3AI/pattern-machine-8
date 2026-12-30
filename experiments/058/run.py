from pathlib import Path
import sys
import numpy as np
from pm8.effects import Effects

BASE=Path(__file__).resolve().parent
CASES=['Store','Queue']
WIDTHS=[4,16]
REGIMES=['Related','Independent']
SEEDS=range(85800,85820)
TESTS=['Familiar','Unfamiliar']
NAMES=['Joint','Relay','Local','Passive','Blind','Wrong','Near','Latent','Idle','Random']
D,B,P=4096,32,32
TIMES=[0,64,511,1024,2047,3072,3584,4095]
K=len(NAMES)


def inputs(seed,n,r):
    rng=np.random.default_rng([seed,58])
    order=rng.permutation(P)
    def unit(shape):
        x=rng.normal(size=(*shape,3))
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    vectors=unit((2,P))
    if r=='Related':vectors[1]=vectors[0]
    axes=unit((2,n))
    ids=np.empty((2,2,D),dtype='i1')
    for w in range(2):
        private=order[16:].reshape(2,8)
        ids[w,0]=rng.choice(np.r_[order[:16],private[w]],D)
        ids[w,1]=rng.choice(private[1-w],D)
    cmd,goal=rng.choice([-1,1],(2,2,D,n)).astype('i1')
    eps=np.stack([rng.normal(0,.13,(D,8,n)),rng.random((D,8,n))])
    eta=rng.normal(0,.05,(2,D,n))
    return order,vectors,axes,ids,cmd,goal,eps,eta


def advance(w,v,u,noise):
    if not w:return v*.84+u*.19+noise
    q=np.rint(v*6)+6
    return (np.clip(q+np.where(noise<.5-.045*(q-6)+u*.22,1,-1),0,12)-6)/6


def practice(w,u,noise,eta):
    state=np.zeros((D+1,u.shape[1]))
    y=eta.copy()
    for t in range(D):
        v=state[t]
        for j in range(8):
            v=advance(w,v,u[t] if j>=3 else 0,noise[t,j])
            y[t]+=v/8
        state[t+1]=v
    return state[:-1],y


def run(seed,n,r,perturb=False):
    order,vectors,axes,ids,cmd,goal,eps,eta=inputs(seed,n,r)
    if perturb:ids[:,1]=np.roll(ids[:,1],13,axis=1)
    rate=np.stack([1.5*vectors[w,ids[w]]@axes[w].T for w in range(2)])
    states,y=map(np.stack,zip(*(practice(w,rate[w,0]*cmd[w],eps[w],eta[w]) for w in range(2))))
    previous=np.zeros_like(y)
    previous[:,1:]=y[:,:-1]
    net=[Effects(P,n) for _ in CASES]
    base=np.empty_like(y)
    slopes=np.empty((2,2,D,K,n))
    for t in range(0,D,B):
        j=slice(t,t+B)
        for w in range(2):
            cue=ids[w,:,j].ravel()
            x=previous[w,j]
            b,s,features=net[w].issue(net[1-w],x,cue,vectors[w,cue])
            base[w,j]=b
            slopes[w,:,j]=s.reshape(2,B,K,n)
            net[w].learn(x,cue[:B],cmd[w,j],y[w,j],b,features)
    act=Effects.choose(np.repeat(base,2,0).reshape(-1,n),
                       slopes.reshape(-1,K,n),np.repeat(goal,2,0).reshape(-1,n)*.7,
                       np.repeat(cmd,2,0).reshape(-1,n)).reshape(slopes.shape)
    out=np.empty_like(slopes)
    for w in range(2):
        u=act[w]*rate[w,:,:,None]
        v=states[w,:,None]
        a=0
        for j in range(8):
            v=advance(w,v,u if j>=3 else 0,eps[w,:,j,None])
            a=a+v/8
        out[w]=a+eta[w,:,None]
    pred=base[:,None,:,None]+slopes*cmd[:,None,:,None]
    alt=base[:,None,:,None]+slopes*act
    return dict(seed=seed,order=order,vectors=vectors,axes=axes,ids=ids,cmd=cmd,goal=goal,
                y=y,act=act,base=base,forecast=np.mean((pred-out[:,:,:,9:])**2,-1),
                cost=np.mean((out-.7*goal[:,None,:,None])**2,-1),
                slope=slopes[:,:,TIMES],pred=pred[:,:,TIMES],alt=alt[:,:,TIMES],out=out[:,:,TIMES],
                previous=previous[:,TIMES],state=states[:,TIMES])


def name(seed,n,r):return BASE/'runs'/f'{seed}-{n}-{r}.npz'
def load(seed,n,r):
    with np.load(name(seed,n,r)) as a:return dict(a)


if __name__=='__main__':
    i=int(sys.argv[1])
    n,r=WIDTHS[i//2],REGIMES[i%2]
    for seed in SEEDS:np.savez_compressed(name(seed,n,r),**run(seed,n,r))
    print(n,r,'complete')
