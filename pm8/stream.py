"""Bounded associative prediction at both sample and arrival rates."""
import numpy as np
from pm8.unit import ridge

CAP=128
METHODS=('event','local','late','direct','recent','clock','informed','original','copy')


def code(x):
    return np.clip(np.rint(4*x),-32,31).astype(np.int16)


def arrivals(x):
    step=np.linalg.norm(np.diff(x,axis=0),axis=1)
    out=np.zeros(len(x),bool)
    if len(step)>64:
        history=np.lib.stride_tricks.sliding_window_view(step,64)[:-1]
        out[65:]=step[64:]>4*np.median(history,axis=1)
    return np.flatnonzero(out)


def keys(x,t,spacing):
    ids=np.maximum(0,t[:,None]-np.arange(5)*np.asarray(spacing).reshape(-1,1))
    return code(x[ids[:,:4]]-x[ids[:,1:]]).reshape(len(t),4*x.shape[1])


def associate(key,value,when,recent=False):
    """Query before writing. The next row is reached only after the target resolves."""
    n,d=value.shape
    cells=np.zeros((CAP,key.shape[1]),np.int16)
    means=np.zeros((CAP,d))
    support=np.zeros(CAP,int)
    last=np.full(CAP,-1,int)
    out=np.zeros((n,d))
    source=np.full(n,-1,np.int32)
    slot=np.full(n,-1,np.int16)
    inspected=np.zeros(n,np.int16)
    occupied=0
    for i in range(n):
        inspected[i]=occupied
        match=-1
        if occupied:
            diff=cells[:occupied]-key[i]
            dist=np.einsum('ij,ij->i',diff,diff,dtype=np.int32)
            k=dist.argmin()
            if dist[k]<=25:
                if recent:
                    k=np.where(dist==dist[k],last[:occupied],-1).argmax()
                match=k
                out[i]=means[k]
                source[i]=last[k]
        # Once resolved, write without seeing the subsequent query.
        if match<0 or recent:
            if recent:
                match=i%CAP
            elif occupied<CAP:
                match=occupied
            else:
                least=np.flatnonzero(support==support.min())
                match=least[last[least].argmin()]
            occupied=min(CAP,occupied+1)
            cells[match]=key[i]
            support[match]=0
        support[match]=min(16,support[match]+1)
        means[match]+=(value[i]-means[match])/support[match]
        last[match]=when[i]
        slot[i]=match
    return out,source,slot,inspected


def timing(t,n):
    # Last measured interval extrapolated once, canceled if overtaken by an arrival.
    due=t[1:]+np.diff(t)-1
    ok=due<np.r_[t[2:],n-1]
    pos=np.flatnonzero(ok)+1
    return due[ok],pos


def event_bank(x,t,recent=False):
    z=x[t]
    # The unresolved last row can be queried. Its dummy write is never read.
    change=code(np.diff(z,axis=0,append=z[-1:]))/4
    query=keys(z,np.arange(len(t)),1)
    raw,source,slot,count=associate(query,change,t,recent)
    return code(raw)/4,source,slot,count


def predict(x,true_times=None):
    """Only the two explicitly privileged controls use true_times."""
    n,d=x.shape
    tick=np.arange(n-1)
    change=np.diff(x,axis=0)
    fast,fsource,_,fcost=associate(keys(x,tick,1),code(change)/4,tick)
    t=arrivals(x)
    message,origin,slot,cost=event_bank(x,t)
    due,pos=timing(t,n)
    # Every column is a separate downward path with a separately fitted reader.
    width=7 if true_times is not None else 1
    down=np.zeros((n-1,width,d))
    down[due,0]=message[pos]
    record=dict(times=t,source=origin,slots=slot,messages=message,due=due,positions=pos,
                fast=fast,fast_source=fsource,comparisons=np.array([fcost.sum(),cost.sum()]))
    if true_times is not None:
        down[due,2]=message[pos-1]
        stride=np.diff(t)[pos-1]
        direct,src,_,count=associate(keys(x,due,stride),code(change[due])/4,due)
        down[due,3]=code(direct)/4
        recent,rsrc,_,_=event_bank(x,t,True)
        down[due,4]=recent[pos]
        oracle,_,_,_=event_bank(x,true_times)
        tau,j=timing(true_times,n)
        down[tau,5]=oracle[j]
        actual=true_times[1:]-1
        idx=np.searchsorted(t,actual,side='right')-1
        down[actual[idx>=0],6]=message[idx[idx>=0]]
        record.update(direct_source=src,recent_source=rsrc,direct_cost=count.sum())
    hist=np.zeros((n-1,width+2,d))
    coeff=np.zeros((1+(n-2)//128,width,2))
    for j,start in enumerate(range(0,n-1,128)):
        if start:
            k=slice(max(start-1024,0),start)
            for m in range(width):
                design=np.column_stack((fast[k].ravel(),down[k,m].ravel()))
                coeff[j,m]=ridge(design,change[k].ravel())
        segment=slice(start,start+128)
        hist[segment,:width]=fast[segment,None,:]*coeff[j,:,0,None]+down[segment]*coeff[j,:,1,None]
        if start>=2048:
            hist[segment,width]=fast[segment]*coeff[16,0,0]+down[segment,0]*coeff[16,0,1]
    hist+=x[:-1,None,:]
    record.update(pred=hist,coeff=coeff,down=down)
    return record
