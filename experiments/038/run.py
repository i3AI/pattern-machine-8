import importlib.util
from pathlib import Path
import numpy as np
from pm8.partial import Sparse,innovation
from pm8.affiliation import dot,sensitivity
from pm8.choice import Choice

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prior',BASE.parent/'037'/'run.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
B,N,ENDS=prior.B,prior.N,prior.ENDS
CASES=['Intact','Fault']
SEEDS=range(83800,83820)
METHODS=['Random','Cycle','Strong','Surprise','Benefit','Greedy']
P=len(METHODS)


def world(seed,case):
    a=prior.world(seed,'Ordered')
    rng=np.random.default_rng([seed,38])
    fault=int(rng.integers(4))
    independent=rng.choice([-1,1],N).astype('b')
    cycle=np.concatenate([rng.permutation(4) for _ in range(N//4)]).astype('b')
    reserve=rng.integers(4,size=N)==0
    if case=='Fault':
        j=fault+4
        x=a['x'][B:3*B,j]
        a['y'][B:3*B,j]=dot(x,a['b'][j])+dot(x,a['v'][j])*independent[B:3*B]+a['noise'][B:3*B,j]
    return dict(a,case=case,fault=fault,independent=independent,cycle=cycle,reserve=reserve)


def run(records):
    n=len(records)
    def stack(k):return np.stack([a[k] for a in records])
    x,y,ref,end,d,cycle,reserve=map(stack,['x','y','ref','end','schedule','cycle','reserve'])
    row=np.repeat(np.arange(n),P)
    i=np.arange(n*P)
    net=Sparse(stack('init')[row])
    choice=Choice(i%P)
    def store(*dims,dtype='f'):return np.empty((n,N,P,*dims),dtype)
    pick=store(dtype='b')
    bids=store(4)
    pred=store(4)
    states=store(3,2)
    writes=store(2,2)
    credit=store(2)
    local=np.empty((n,N,8),'f')
    snap=[]
    def save():
        # Other 037 controls in Sparse have no connections to Teach.
        fields=[net.u,net.w,net.theta[:,2],net.history[:,2],net.ring[:,2],choice.w]
        snap.append(np.concatenate([a.reshape(n,P,-1) for a in fields],2))
    for t in range(N):
        j=t%4
        if t%1024==0:save()
        if j==0:net.issue(t)
        f=net.g[:,2,None]*net.p[:,2,j]
        bx=x[row,t,4:8]
        hh=sensitivity(net.w[:,4:8],bx)
        random=ref[row,t]-4
        scores,q=choice.choose(bx,hh,random,cycle[row,t],reserve[row,t],t>=B)
        pick[:,t]=q.reshape(n,P)
        bids[:,t]=scores.reshape(n,P,4)
        b=q+4
        s=net.observe_early(j,b,x[row,t,b],y[row,t,b])[:,2]
        # Exogenous query for evaluation only.
        r=y[row,t,random+4]-dot(net.u[i,random+4],bx[i,random])
        probe=(f+innovation(hh[i,random],r,f)).clip(-2,2)
        states[:,t]=np.stack([s,probe,f],1).reshape(n,P,3,2)
        a=end[row,t]
        active=a[:,None]//8*8+np.arange(4)
        xx=x[row[:,None],t,active]
        h=sensitivity(net.w[i[:,None],active],xx)
        base=dot(net.u[i[:,None],active],xx)
        actual=base+dot(h,s[:,None])
        pred[:,t]=actual.reshape(n,P,4)
        local[:,t]=dot(net.u[::P,ENDS],x[:,t,ENDS])
        # The bidder receives only one resulting score.
        before=base[i,a%4]+dot(h[i,a%4],f)
        outcome=y[row,t,a]
        benefit=(outcome-before)**2-(outcome-actual[i,a%4])**2
        surprise=(net.early[3]-dot(net.early[2],f))**2
        credit[:,t]=np.stack([surprise,benefit],1).reshape(n,P,2)
        choice.credit(surprise,benefit)
        from_b=(d[row,t]==1)|(d[row,t]==2)
        net.resolve(j,a,x[row,t,a],outcome,from_b)
        writes[:,t]=np.where(from_b[:,None,None],net.w[i,a],0.).reshape(n,P,2,2)
    save()
    return [dict(pred=pred[k],local=local[k],pick=pick[k],bids=bids[k],states=states[k],
        writes=writes[k],credit=credit[k],state=np.stack(snap,1)[k]) for k in range(n)]


def readouts(a):
    """Read current and frozen maps before each update from the recorded writes."""
    x=a['x'][:,ENDS]
    s=a['states'].astype(float)
    u=a['local'].astype(float)
    ref=a['state'][4,0]
    old_u=dot(ref[:24].reshape(12,2)[ENDS],x)
    old_h=sensitivity(ref[24:72].reshape(12,2,2)[ENDS],x)
    old=old_u[:,None]+np.einsum('tpi,tki->tpk',s[:,:,1],old_h)
    h=np.empty((N,P,8,2))
    train=(a['schedule']==1)|(a['schedule']==2)
    for k,r in enumerate(ENDS):
        times=np.flatnonzero(train&(a['end']==r))
        w=np.concatenate([np.broadcast_to(a['init'].reshape(12,2,2)[r],(1,P,2,2)),a['writes'][times]],0)
        h[:,:,k]=sensitivity(w[np.searchsorted(times,np.arange(N))],x[:,k,None])
    out=u[:,None,None]+np.einsum('tpki,tpji->tpjk',h,s)
    old[:B]=out[:B,:,1]
    return np.concatenate([out,old[:,:,None]],axis=2).reshape(N,P,4,2,4)


def load(seed,case):
    with np.load(BASE/'runs'/f'{seed}_{case}.npz') as z:return dict(z)


if __name__=='__main__':
    records=[world(s,c) for s in SEEDS for c in CASES]
    for a,v in zip(records,run(records)):
        np.savez_compressed(BASE/'runs'/f"{a['seed']}_{a['case']}.npz",**a,**v)
        print(a['seed'],a['case'],flush=True)
