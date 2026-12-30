from pathlib import Path
import numpy as np
from pm8.hold import Unit,gate,write,weights
from pm8.substitute import Bank
BASE=Path(__file__).resolve().parent
D=12288
SEEDS=range(86300,86316)
DOM=['Pitch','Motion']
NAMES=['Carry','Relay','Now','Rate','Regular','Wrong','Fast','Old','Raw','Repeat','Zero','Given']
S=4096
def cue(rng,p,mat):
    flag=rng.random(len(p))<p
    i=np.where(flag,3,rng.integers(0,3,len(p)))
    a=np.column_stack((2*(i%2)-1,2*(i//2)-1,rng.choice([-1,1],(len(p),2))))
    return np.column_stack((np.ones(len(p)),a@mat+rng.normal(0,.12,(len(p),4)))),flag

def generate(seed,k):
    a=np.random.default_rng(seed)
    mats=[np.linalg.qr(a.normal(size=(4,4)))[0] for _ in range(2)]
    r=np.random.default_rng([seed,k,63])
    mid=np.arange(D)//S==1
    count=r.integers(np.where(mid,4,1),np.where(mid,13,6))
    end=np.cumsum(count)-1
    n=end[-1]+1
    stretch=np.repeat(mid,count)
    xf,zf=cue(r,np.where(stretch,.1,.25),mats[0])
    xs,zs=cue(r,np.where(mid,.1,.25),mats[1])
    if k:
        th=r.uniform(0,2*np.pi)+np.cumsum(r.normal(0,.85,n))
        v=np.column_stack((np.cos(th),np.sin(th)))*np.sqrt(2)
    else:v=r.uniform(-np.sqrt(3),np.sqrt(3),(n,1))
    v*=1+.5*stretch[:,None]
    obs=v+r.normal(0,.05,v.shape)
    def ix(z):return np.maximum.accumulate(np.where(z,np.arange(len(z))+1,0))
    def select(x,idx):return np.vstack((np.zeros((1,x.shape[1])),x))[idx]
    index=ix(zs)
    truth=select(select(v,ix(zf)[end]),index)
    y=truth+r.normal(0,.08,truth.shape)
    pad=lambda x:np.pad(x,((0,0),(0,1-k)))
    return dict(xf=xf,xs=xs,zf=zf,zs=zs,count=count,end=end,v=pad(obs),y=pad(y),
                age=np.arange(D)+1-index,truth=pad(truth))

def raw(records):
    results=np.zeros((len(records),2,D,2))
    history=np.stack([np.pad(r['v'],((3,0),(0,0)))[r['end'][:,None]+np.arange(4)].transpose(0,2,1) for r in records])
    for k in range(2):
        fitted=Bank(len(records)//2,4,1)
        y=np.stack([r['y'] for r in records[k::2]])
        for t in range(0,D,32):
            j=slice(t,t+32)
            for side in range(2):
                k0=k^side
                x=history[k0::2,j,:1+k0].reshape(fitted.w.shape[0],-1,4)
                results[k0::2,side,j,:1+k0]=fitted(x).reshape(len(y),32,1+k0)
            fitted.observe(history[k::2,j,:1+k].reshape(len(y),-1,4),y[:,j,:1+k].reshape(len(y),-1,1))
    return results

def simulate(seeds):
    records=[generate(s,k) for s in seeds for k in range(2)]
    n=len(records)
    dim=(1+np.arange(n)%2)[:,None,None]
    idx=np.arange(n)
    fast,slow=Unit(n),Unit(n)
    pad=lambda key:np.stack([np.pad(r[key],[(0,max(len(t[key]) for t in records)-len(r[key]))]+[(0,0)]*(r[key].ndim-1)) for r in records])
    count,xs,y,zs,xf,v,zf=map(pad,['count','xs','y','zs','xf','v','zf'])
    ptr=np.zeros(n,int)
    high=low=np.zeros((n,2))
    jac=np.zeros((n,2,5))
    pred=np.zeros((n,2,D,len(NAMES),2))
    pred[:,:,:,8]=raw(records)
    pred[:,0,1:,9]=y[:,:-1]
    gw=np.empty((n,2,D,2,6))
    params=np.empty((n,D,2,4,5))
    for t in range(D):
        params[:,t,0]=fast.w
        params[:,t,1]=slow.w
        fw,sw=weights(fast.w),weights(slow.w)
        if t==S:
            old=slow.h[:,:,0].copy()
            frozen=sw[:,:,0].copy()
        for j in range(count[:,t].max()):
            active=count[:,t]>j
            addr=np.minimum(ptr,xf.shape[1]-1)
            u=v[idx,addr]
            g=fast.arrive(np.broadcast_to(u[:,None,None],fast.h.shape),xf[idx,addr],fw,active)
            low=np.where((active & zf[idx,addr])[:,None],u,low)
            gw[active,:,t,0]=g[active]
            ptr+=active
        h=slow.arrive(fast.h,xs[:,t],sw)
        gw[:,:,t,1]=h
        high=np.where(zs[:,t,None],low,high)
        if t>=S:old=write(old,fast.h[:,:,0],gate(frozen,xs[:,t,None]))
        pred[:,:,t,:6]=slow.h
        pred[:,:,t,6]=fast.h[:,:,0]
        pred[:,:,t,7]=old if t>=S else slow.h[:,:,0]
        pred[:,:,t,11]=high[:,None]
        a=h[:,0,1,None,None]
        jac=(1-a)*jac+a*fast.e[:,1]
        r=y[:,t,None]-slow.h[:,0,:4]
        slow.learn(r,dim)
        original=fast.e[:,1].copy()
        fast.e[:,1]=jac
        credit=h[:,0,:4,None]*r
        credit[:,1]=r[:,1]
        fast.learn(credit,dim)
        fast.e[:,1]=original
    assert (ptr==count.sum(1)).all()
    for i,seed in enumerate(seeds):
        j=slice(2*i,2*i+2)
        yield dict(seed=seed,pred=pred[j],gate=gw[j],w=params[j],count=count[j],y=y[j],zs=zs[j],
                   last=np.stack([r['zf'][r['end']] for r in records[j]]),age=np.stack([r['age'] for r in records[j]]))
def name(s):return BASE/'runs'/f'{s}.npz'
def load(s):
    with np.load(name(s)) as z:return dict(z)
if __name__=='__main__':
    for s,a in zip(SEEDS,simulate(SEEDS)):
        np.savez_compressed(name(s),**a)
        print(s,flush=True)
