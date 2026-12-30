"""Local credit through a bounded trace of 025 event addresses."""
import numpy as np
from pm8.stream import CAP, code, arrivals, timing, event_bank

METHODS=('Shared','Local','Broken','Old','Pairs','Additive','Long','Strict','Copy')
FREEZE=12000
STEP=.12


def capacity(d):
    return CAP*(16*d+16+16*(d+1))//(40*d+16)


def long_bank(z):
    d=z.shape[1]
    size=capacity(d)
    diff=code(np.diff(z,axis=0,prepend=z[:1]))
    key=diff[np.maximum(0,np.arange(len(z))[:,None]-np.arange(16))].reshape(len(z),-1)
    cells=np.empty((size,16*d),np.int16)
    means=np.zeros((size,d))
    support=np.zeros(size,int)
    last=np.zeros(size,int)
    n=0
    forecasts=np.zeros((len(z),2,d))
    cost=0
    for i,x in enumerate(key):
        if i:
            v=diff[i]/4
            support[k]=min(16,support[k]+1)
            means[k]+=(v-means[k])/support[k]
            last[k]=i
        cost+=n
        if n:
            delta=cells[:n]-x
            ds=np.einsum('ij,ij->i',delta,delta,dtype=np.int32)
            k=ds.argmin()
            forecasts[i,0]=means[k]
            if ds[k]<=25:
                forecasts[i,1]=means[k]
                continue
        if n<size:
            k=n
            n+=1
        else:
            pool=np.flatnonzero(support==support.min())
            k=pool[last[pool].argmin()]
        cells[k]=x
        support[k]=0
    return code(forecasts)/4,cost


def feedback(samples,local,slots,source,seed):
    n,d=samples.shape
    rng=np.random.default_rng([seed,26])
    u0=rng.normal(0,.1,(CAP,2))
    w0=rng.normal(0,.1,(CAP,d,2))
    u,w=u0.copy(),w0.copy()
    pair=np.zeros((CAP,CAP,d))
    add=np.zeros((CAP,d))
    z=np.zeros((n,2))
    trace=np.full((n,6),-1,np.int16)
    readers=np.zeros((n,d,2))
    out=np.repeat(local[:,None,:],len(METHODS),axis=1)
    out[:,-1]=0
    target=code(np.diff(samples,axis=0))/4
    valid=[]
    old=w.copy()
    for i,j in enumerate(slots):
        # The previous outcome has now been observed. Freeze before the next query.
        if i==FREEZE:
            old=w.copy()
        if i:
            out[i,2]+=out[i-1,0]-local[i-1]
        if source[i]<0:
            w[j]=w0[j]
            u[j]=u0[j]
            pair[j]=0
            pair[:,j]=0
            add[j]=0
            valid=[(t,k) for t,k in valid if k!=j]
        valid=[(t,k) for t,k in valid if t>=i-10]
        if source[i]<0:
            continue
        keys=sorted({k for t,k in valid if t<=i-5})
        valid.append((i,j))
        if not keys:
            continue
        ids=np.asarray(keys)
        trace[i,:len(keys)]=ids
        scale=1/len(keys)**.5
        z[i]=u[ids].sum(0)*scale
        readers[i]=w[j]
        out[i,0]+=4*(w[j]@z[i])
        if i>=FREEZE:
            out[i,3]+=4*(old[j]@z[i])
        out[i,4]+=4*scale*pair[j,ids].sum(0)
        out[i,5]+=4*scale*add[ids].sum(0)
        if i+1==n:
            break
        # Offline loop advances to the next arrival here. No later input enters out[i].
        e=np.clip((target[i]-out[i,[0,4,5]])*.25,-1,1)
        backward=w[j].T@e[0]/max(1,(w[j]**2).sum())
        w[j]=np.clip(w[j]+STEP*np.outer(e[0],z[i])/max(1,z[i]@z[i]),-2,2)
        u[ids]=np.clip(u[ids]+STEP*scale*backward,-2,2)
        pair[j,ids]+=STEP*scale*e[1]
        add[ids]+=STEP*scale*e[2]
    return dict(content=out,z=z,reader=readers,trace=trace,frozen=old)


def schedule(x,t,content):
    due,pos=timing(t,len(x))
    delta=np.diff(x,axis=0)
    delivery=np.zeros((len(delta),len(METHODS),x.shape[1]))
    delivery[due]=content[pos]
    gains=np.zeros(((len(delta)+127)//128,len(METHODS)))
    for k in range(1,len(gains)):
        b=128*k
        a=slice(max(0,b-1024),b)
        y=delta[a]
        v=delivery[a]
        gains[k]=np.einsum('ijk,ik->j',v,y)/(np.einsum('ijk,ijk->j',v,v)+.001*y.size)
    gains[:,3]=gains[:,0]
    return dict(due=due,pos=pos,gains=gains)


def predict(x,seed):
    t=arrivals(x)
    local,source,slots,cost=event_bank(x,t)
    result=feedback(x[t],local,slots,source,seed)
    long,search=long_bank(x[t])
    result['content'][:,6:8]=long
    result.update(schedule(x,t,result['content']))
    return dict(times=t,source=source,slots=slots,cost=np.array([cost.sum(),search]),**result)
