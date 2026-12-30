from pathlib import Path
import numpy as np
from pm8.affiliation import dot,sensitivity
from pm8.horizon import Readers,Clock

BASE=Path(__file__).resolve().parent
SEEDS=range(83500,83520)
CASES=['Ordered','Scrambled']
METHODS=['Shared','Joint','Frozen','Copy','Late','Direct','Old','Local','Live']
B=4096
N=B*4

def circle(a):
    return np.stack([np.cos(a),np.sin(a)],-1)


def world(seed,case):
    rng=np.random.default_rng([seed,35])
    phase=rng.uniform(0,2*np.pi,6)
    period=rng.uniform(7,23,6)
    x=np.empty((N,12,2))
    x[:,:6]=circle(phase+(2*np.pi/period+rng.normal(0,.08,(N,6))).cumsum(0))
    x[:,6:]=np.array([[1,0],[0,1],[-1,0],[0,-1]])[rng.integers(4,size=(N,6))]
    b=.45*circle(rng.uniform(0,2*np.pi,12))
    v=.9*circle(rng.uniform(0,2*np.pi,12))
    labels=np.r_[0,rng.permutation([0,1,1]),rng.permutation([0,0,1,1]),rng.permutation([0,0,1,1])]
    noise=rng.normal(0,.06,(N,12))
    init=rng.normal(0,.25,(3,4,2,2))
    schedule=np.concatenate([rng.permutation(np.arange(32)%2+2 if 128<=i<256 else np.arange(32)%4)
                             for i in range(N//32)]).astype('b')
    z=np.where(rng.random((N,2))<.08,-1,1).astype('b')
    z[:16]=rng.choice([-1,1],(16,2))
    for t in range(16,N):
        a,c,p=(7,13,-1) if B<=t<3*B else (5,11,1)
        z[t,0]*=p*z[t-a,0]
        z[t,1]*=-p*z[t-c,1]
    order=np.arange(N)
    if case=='Scrambled':
        order=np.concatenate([rng.permutation(B)+k*B for k in range(4)])
    z=z[order]
    y=dot(x,b)+dot(x,v)*z[:,labels]+noise
    return dict(x=x,b=b,v=v,labels=labels,noise=noise,y=y,z=z,order=order.astype('i'),
                seed=seed,case=case,schedule=schedule,init=init)


def run(records):
    n=len(records)
    def stack(k):return np.stack([r[k] for r in records])
    x=stack('x').reshape(n,N,3,4,2)
    y=stack('y').reshape(n,N,3,4)
    schedule=stack('schedule')
    reader=Readers(stack('init'))
    upper=Clock(n)
    pred=np.empty((n,N,2,len(METHODS),4),'f')
    packets=np.empty((n,N,5,2),'f')
    measured=np.empty((n,N,2))
    snapshots=[]
    i=np.arange(n)[:,None]
    joint=np.empty((n,4,2))
    delta=np.empty((n,4,4,2))
    def save():
        snapshots.append(np.concatenate([a.reshape(n,-1) for a in (
            reader.u,reader.w,upper.shared,upper.joint,upper.direct,upper.history,upper.previous)],axis=1))
    for start in range(0,N,4):
        if start%1024==0:save()
        if start==B:
            upper.frozen=upper.shared.copy()
            reader.capture()
        packet,direct=upper.issue()
        packets[:,start:start+4]=packet
        which=(schedule[:,start:start+4]>=2).astype(int)
        for j in range(4):
            t=start+j
            f=x[:,t][:,[0,2]]
            answers=reader.blind(f,packet[:,j],direct[:,j])
            pred[:,t,:,:8]=answers
            h=sensitivity(reader.w[:,[0,2]],f)
            ids=np.column_stack([np.ones(n,int),2*which[:,j]])
            # Codes 1 and 2 have B as donor. No hidden endpoint reaches observe.
            source=(schedule[:,t]==1)|(schedule[:,t]==2)
            measured[:,t],joint[:,j],delta[:,j]=reader.observe(
                x[i,t,ids],y[i,t,ids],which[:,j],source,packet[:,j,1],direct[:,j])
            pred[:,t,:,8]=answers[:,:,7]+dot(h,measured[:,t,None,None,:])
        upper.resolve(measured[:,start:start+4],packet[:,:,0],joint,which,delta)
    save()
    return dict(pred=pred,packets=packets,measured=measured,state=np.stack(snapshots,1))


def load(seed,case):
    with np.load(BASE/'runs'/f'{seed}_{case}.npz') as f:return dict(f)


if __name__=='__main__':
    records=[world(s,c) for s in SEEDS for c in CASES]
    result=run(records)
    for i,a in enumerate(records):
        np.savez_compressed(BASE/'runs'/f"{a['seed']}_{a['case']}.npz",**a,**{k:v[i] for k,v in result.items()})
        print(i,flush=True)
