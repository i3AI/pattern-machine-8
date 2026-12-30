"""Alternative six-number messages and online coordinate systems for 062."""
import numpy as np
from pm8.substitute import Bank

class Sensory:
    def __init__(self,count,projection,predict):
        self.projection=projection
        self.encoder=Bank(count,18,6) if predict else None
        self.time=Bank(count,6,6)
        self.back=Bank(count,6,18)
        self.correction=Bank(count,18,6)
        self.last=np.zeros((count,1,6))
        self.previous=None
    def issue(self,x,mask):
        raw=x@self.projection
        z=self.encoder(x) if self.encoder else raw
        h=np.concatenate([self.last,z[:,:-1]],1)
        f=self.time(h)
        delta=(x-self.back(f))*mask
        self.last=z[:,-1:].copy()
        self.record=x,raw,h,z,f,delta
        return f+self.correction(delta),z
    def observe(self):
        x,raw,h,z,f,delta=self.record
        self.time.observe(h,z);self.back.observe(z,x);self.correction.observe(delta,z-f)
        if self.encoder:
            if self.previous is None:self.encoder.observe(x[:,:-1],raw[:,1:])
            else:self.encoder.observe(np.concatenate([self.previous,x[:,:-1]],1),raw)
            self.previous=x[:,-1:].copy()

class Reference:
    """Axes are schedule replica, alignment, representation, source, input, output."""
    def __init__(self,s,n):
        self.q=np.tile(np.eye(6),(s,4,3,n,1,1))
        self.c=np.zeros_like(self.q[:,:3])
        self.g=np.zeros_like(self.q[:,0])
    def send(self,x):
        return x[:,None]@self.q
    def update(self,z,spoken,freeze):
        u=spoken[:,:3]
        sums=u.sum(3,keepdims=True)
        target=(sums-u)/(u.shape[3]-1)
        target[:,1]=sums[:,1]/u.shape[3]
        self.c=.9*self.c+z[:,None].swapaxes(-1,-2)@target
        self.g=.9*self.g+z.swapaxes(-1,-2)@z
        a,_,b=np.linalg.svd(self.c[:,:2]+.1*self.q[:,:2])
        self.q[:,:2]=a@b
        if freeze:
            penalty=1+.1*np.diagonal(self.g,axis1=-1,axis2=-2).mean(-1)[...,None,None]
            self.q[:,2]=np.linalg.solve(self.g+penalty*np.eye(6),self.c[:,2]+penalty*self.q[:,2])
        else:
            self.q[:,2:]=self.q[:,:1]
