"""Propagate first-order predictions upward and local quadratic requests back down."""
import numpy as np
from pm8.requests import decide


class Contacts:
    def __init__(self,model,shift=False):
        self.n=n=model.n
        self.idx=model.slots.reshape(-1,n,3).copy()
        self.j=model.slope.reshape(-1,n,3).copy()
        if shift:
            which=(self.idx>=0)&(self.idx<n)
            self.idx[which]=(self.idx[which]+1)%n
        # Contacts with other past observations have zero current slope.
        self.rows=np.arange(len(self.idx))[:,None,None]
        self.idx=self.idx.clip(min=0)
        self.dest=(self.rows*(2*n)+self.idx).ravel()

    def forward(self,x):
        return (self.j*x[self.rows,self.idx]).sum(2)

    def back(self,v,h):
        shape=(len(v),2*self.n)
        def aggregate(x):
            return np.bincount(self.dest,x.ravel(),minlength=shape[0]*shape[1]).reshape(shape)
        return aggregate(v[:,:,None]*self.j),aggregate(h[:,:,None]*self.j**2)

    def command(self,base,goal):
        v,h=self.back(goal-base,np.ones_like(goal))
        return decide(v[:,:self.n],h[:,:self.n])


class Route:
    def __init__(self,low,upper,b,u):
        self.low,self.upper=low,upper
        self.b=b
        self.idle=u+upper.forward(np.concatenate([b,np.zeros_like(b)],axis=1))

    def command(self,goal):
        n=self.low.n
        v,h=self.upper.back(goal-self.idle,np.ones_like(goal))
        a,d=self.low.back(v[:,:n],h[:,:n])
        return decide(a[:,:n]+v[:,n:],d[:,:n]+h[:,n:])

    def predict(self,command):
        return self.idle+self.upper.forward(np.concatenate([self.low.forward(command),command],1))
