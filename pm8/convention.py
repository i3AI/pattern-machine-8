"""Align a private effect prediction to recent predictions by other actors."""
import numpy as np
from pm8.substitute import Bank


def others(x):
    return (x.sum(axis=0,keepdims=True)-x)/(len(x)-1)


class Agreement:
    def __init__(self,count,width,delay=0):
        self.q=np.tile(np.eye(width),(count,1,1))
        self.cross=np.zeros_like(self.q)
        self.history=np.zeros((count,delay,width))

    def send(self,x):
        return x@self.q

    def learn(self,own,spoken):
        target=others(spoken)
        lag=self.history.shape[1]
        if lag:
            target=np.concatenate((self.history,target),axis=1)
            self.history=target[:,-lag:].copy()
            target=target[:,:-lag]
        self.cross=.9*self.cross+own.transpose(0,2,1)@target
        u,_,vt=np.linalg.svd(self.cross+.1*self.q)
        self.q=u@vt


class Unconstrained:
    def __init__(self,count,width):
        self.fit=Bank(count,width,width)
        self.fit.w[:,1:]=np.eye(width)

    def send(self,x):
        return self.fit(x)

    def learn(self,own,spoken):
        self.fit.observe(own,others(spoken))
