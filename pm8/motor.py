"""Predict either a preceding command or a future observation by the same local rule."""
import numpy as np
from pm8.requests import decide


class BlockFit:
    def __init__(self,width,n):
        self.n=n
        self.dim=width+1
        self.stats=np.zeros((self.dim,self.dim+n))
        self.w=np.zeros((self.dim,n))

    def observe(self,x,y):
        a=np.column_stack([np.ones(len(x)),x])
        self.stats=.9*self.stats+a.T@np.column_stack([a,y])
        self.w=np.linalg.solve(self.stats[:,:self.dim]+np.eye(self.dim),self.stats[:,self.dim:])

    def predict(self,x):
        return self.w[0]+x@self.w[1:]

    def request(self,prior,target):
        sensitivity=self.w[-self.n:]
        base=self.w[0]+prior@self.w[1:-self.n]
        return decide((target-base)@sensitivity.T,(sensitivity**2).sum(1))
