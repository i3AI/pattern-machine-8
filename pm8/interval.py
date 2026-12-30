"""Short local predictions decide which movements contribute to the same record."""
import numpy as np
from pm8.consequence import transpose,normalize
from pm8.retention import features

def prefix(x):
    return np.concatenate([np.zeros_like(x[:,:1]),np.cumsum(x,axis=1)],1)

def fit_score(g,c):
    # Amount of penalized squared error saved relative to zero prediction.
    return (np.linalg.solve(g+np.eye(g.shape[-1]),c)*c).sum((-1,-2))

def peaks(score):
    p=np.pad(score,((0,0),(2,2)),constant_values=-np.inf)
    return (score>np.maximum(p[:,:-4],p[:,1:-3]))&(score>=np.maximum(p[:,3:-1],p[:,4:]))

def statistics(u,y):
    return prefix(np.concatenate((u[...,None]*u[...,None,:],
                                  u[...,None]*y[...,None,:],
                                  y[...,None]*y[...,None,:]),axis=-1))
def gains(stats,y):
    a=stats[:,:-24:4,:,:12];c=stats[:,24::4,:,:12];mid=stats[:,12:-12:4,:,:12]
    def fit(z):return fit_score(z[...,:6],z[...,6:])
    effect=fit(mid-a)+fit(c-mid)-fit(c-a)
    z=prefix(y)
    l=z[:,12:-12:4]-z[:,:-24:4];r=z[:,24::4]-z[:,12:-12:4]
    sight=((l*l+r*r)/13-(l+r)**2/25).sum(-1)
    return effect,sight

def edges(mask,length):
    count=mask.sum(1)+1
    end=np.full((len(mask),count.max()),length,dtype=int)
    row,i=np.nonzero(mask)
    end[row,np.arange(len(i))-np.repeat((count-1).cumsum()-(count-1),count-1)]=12+4*i
    return end

def select(end,sums,weights,forecast,ties,k,rolling=False,random=False):
    row=np.arange(len(end))[:,None]
    start=end-20 if rolling else np.column_stack([np.zeros(len(end),int),end[:,:-1]])
    length=end-start
    ranks=ties[row,end-1]
    tag=(sums[row,end,:2]-sums[row,start,:2])
    tag/=np.maximum(1e-12,np.linalg.norm(tag,axis=-1,keepdims=True))
    design=features(tag,forecast)
    priority=np.zeros_like(ranks) if random else design@weights
    ranks=np.where(length,ranks,-np.inf)
    reserve=np.partition(ranks,-k//4,axis=1)[:,-k//4,None]
    priority=np.where(length==0,-np.inf,np.where(ranks>=reserve,np.inf,priority))
    ix=np.lexsort((ranks,priority),axis=1)[:,-k:]
    left=start[row,ix];right=end[row,ix]
    contents=(sums[row,right,2:]-sums[row,left,2:])/np.sqrt(np.maximum(1,right-left)[...,None])
    return left,right,design[row,ix],contents

def match(stats,query,left,right):
    row=np.arange(len(left))[:,None,None]
    g=stats[row,right]-stats[row,left]
    uu,uy,yy=np.split(g,3,axis=-1)
    f=np.linalg.solve(uu+np.eye(6),uy)
    b=np.linalg.solve(yy+np.eye(6),transpose(uy))
    code=f@b
    sim=(code*query[:,None,None]).sum((-1,-2))/np.maximum(np.linalg.norm(code,axis=(-2,-1)),1e-12)
    return np.where(right>left,sim,-1)
