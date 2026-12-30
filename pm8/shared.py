"""Slow response banks trained with the mean of member cost functions."""
import numpy as np
from pm8.outcome import Outcome,combine


class Shared:
    def __init__(self,mask,width=9):
        self.mask=mask.copy()
        self.width=width
        self.fit=Outcome(len(mask)*mask.shape[1],width)

    def issue(self,h):
        self.h=np.repeat(h[:,:self.width],self.mask.shape[1],axis=0)
        return combine(self.h,self.fit.weights()).reshape(*self.mask.shape[:2],4)

    def observe(self,gram,cross):
        weights=self.mask/self.mask.sum(2,keepdims=True).clip(min=1)
        g=weights@gram.reshape(len(weights),-1,16)
        c=weights@cross
        self.fit.observe(self.h,g.reshape(-1,4,4),c.reshape(-1,4))


class Choice:
    def __init__(self,initial):
        self.initial=initial
        self.diff=np.zeros_like(initial,dtype=float)

    def select(self):
        return np.where(self.diff==0,self.initial,self.diff>0).astype(int)

    def observe(self,w,gram,cross,active):
        # Common constant cancels when comparing the two actions.
        diff=w[:,0]-w[:,1]
        total=w[:,0]+w[:,1]
        d=(gram@total[:,None,:,None])[...,0]-2*cross
        self.diff=.8*self.diff+active*(d*diff[:,None]).sum(2)/57


class Supported(Shared):
    """Update both cost and forgetting in proportion to current membership."""
    def observe(self,gram,cross):
        count=self.mask.sum(2).reshape(-1,1,1)
        rate=count*self.mask.shape[1]/self.mask.shape[2]
        # Outcome.observe handles a unit step. Scale previous moments so
        # the net retention after that operation is 1 - .02 * rate.
        self.fit.gram*=(1-.02*rate)/.98
        self.fit.cross*=(1-.02*rate)/.98
        weights=self.mask*(self.mask.shape[1]/self.mask.shape[2])
        g=weights@gram.reshape(len(weights),-1,16)
        c=weights@cross
        self.fit.observe(self.h,g.reshape(-1,4,4),c.reshape(-1,4))
