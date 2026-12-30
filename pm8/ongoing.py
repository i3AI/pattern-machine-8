"""Local memory with continuous eligibility and concurrent reads and writes."""
import numpy as np
from pm8.interval import statistics, prefix, gains, peaks

from pm8.consequence import transpose

def segments(g,y):
    score=gains(g,y)[0]
    # The last two peaks are never eligible without 20 ticks of evidence.
    return 12+4*np.flatnonzero(peaks(score)[0])

def encode(g,lo,hi):
    uu,uy,yy=np.split(g[hi]-g[lo],3,-1)
    z=np.linalg.solve(uu+np.eye(6),uy)@np.linalg.solve(yy+np.eye(6),transpose(uy))
    z=z.reshape(-1,36)
    return z/np.linalg.norm(z,axis=-1,keepdims=True)

def summarize(g,summed,forecast,end):
    start=np.r_[0,end[:-1]]
    address=encode(g,start,end)
    data=summed[end]-summed[start]
    tag=data[:,:2]/np.linalg.norm(data[:,:2],axis=1,keepdims=True)
    x=data[:,2:]/np.sqrt(end-start)[:,None]
    f=np.column_stack([
        np.ones(len(end)),(tag[:,:,None]*forecast[end//12-1,None,:]).reshape(-1,4)])
    # Column zero is a null record. The others are indexed in completion order.
    return np.pad(np.column_stack([start,end,address,x,f]),((1,0),(0,0)))

def compete(ids,arrivals,records,priority,now,k):
    """One candidate at most per row per decision. Keep ages sorted."""
    i=np.arange(len(ids))[:,None]
    joined=np.column_stack([ids,arrivals])
    data=records[i,joined]
    valid=(joined>0)&(data[:,:,1]>=now-104*k)
    rank=(data[:,:,46:]*priority[:,None]).sum(2)
    # Age order resolves equal value. Recent has all-zero priority.
    newest=np.cumsum(valid[:,::-1],axis=1)[:,::-1]<=k//4
    rank=np.where(valid,np.where(newest,np.inf,rank),-np.inf)
    remove=rank.argmin(1)
    col=np.arange(k)[None]
    return np.where(valid,joined,0)[i,col+(col>=remove[:,None])]

def design(cue,x,similarity,options):
    # Per-action work-independent features for reading a memory.
    local=(options*cue[:,:,None,:]).sum(-1)
    mem=x@options.swapaxes(-1,-2)
    sim=similarity[...,None]
    phi=np.stack([np.broadcast_to(local[:,:,None],mem.shape),mem,mem*sim,mem*sim*sim],-1)
    return phi
