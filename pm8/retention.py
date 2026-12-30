"""Forecast what to retain, then forecast from what survived."""
import numpy as np
from pm8.contact import fit

class Moments:
    """Same fit for the slow context, event use and returned evidence."""
    def __init__(self,d,n=1):
        self.g=np.zeros((n,d+1,d+1))
    def issue(self):
        return fit(self.g)
    def learn(self,x,y):
        z=np.concatenate([x,y[...,None]],axis=-1)
        self.g=.8*self.g+z.swapaxes(-1,-2)@z

def features(tag,forecast):
    x=(tag[..., :,None]*forecast[...,None,None,:]).reshape(*tag.shape[:-1],4)
    return np.concatenate([np.ones_like(x[...,:1]),x],axis=-1)

def retain(value,ties,k):
    # Sort is an offline vectorization of keeping the best K in a heap.
    # Highest K/4 random ranks are reserved for exploration.
    ties=np.broadcast_to(ties,value.shape)
    ix=np.lexsort((ties,np.where(ties>=value.shape[-1]-k//4,np.inf,value)),axis=-1)
    return ix[...,-k:]

def lookup(sim,slots):
    top=np.take_along_axis
    similarity=top(sim[:,None,:],slots,axis=-1)
    pick=similarity.argmax(-1,keepdims=True)
    best=top(slots,pick,axis=-1)[...,0]
    return np.where(similarity.max(-1)>=.65,best,-1)

def previous(values):
    return np.concatenate([np.zeros_like(values[:1]),values[:-1]])
