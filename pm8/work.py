"""Local work prediction and variations preserving its predicted output."""
import numpy as np
from pm8.retention import Moments
from pm8.consequence import regress,normalize,transpose

def sq(x):
    return np.sum(x*x,axis=-1,keepdims=True)

def directed(v,w,z,method):
    slope=v@w
    if not np.any(w):
        return z
    base=slope/np.maximum(sq(slope),.25)
    if method=='Work':
        return base
    if method!='Noise':
        z=z-slope*(z*slope).sum(-1,keepdims=True)/sq(slope)
    extra=z*np.sqrt(5/sq(z))
    if method=='Switch':
        same=np.zeros(v.shape[:-1],bool)
        same[...,1:]=np.all(v[...,1:,:]==v[...,:-1,:],axis=-1)
        extra=extra*same[...,None]
    return base+extra

class Worker(Moments):
    def __init__(self):
        super().__init__(36)
    def update(self,v,u,y):
        x=(v[...,None]*u[...,None,:]).reshape(1,-1,36)
        self.learn(x,y.reshape(1,-1))

def address(u,y):
    return normalize(regress(u,y)@regress(y,u))

def scores(code,query):
    return (code*query[:,None]).sum((-2,-1))
