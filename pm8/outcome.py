"""Learn a linear map of slow messages into local forecast weights."""
import numpy as np


class Outcome:
    def __init__(self,n,width):
        self.gram=np.zeros((n,width*4,width*4))
        self.cross=np.zeros((n,width*4,1))
        self.width=width

    def weights(self):
        return np.linalg.solve(self.gram+np.eye(4*self.width),self.cross).reshape(-1,self.width,4)

    def observe(self,h,gram,cross):
        # Each receiver returns only the local quadratic, shared across its candidate maps.
        hh=h[:,:,None]*h[:,None,:]
        self.gram*=.98
        self.gram+=np.einsum('bij,bkl->bikjl',hh,gram).reshape(self.gram.shape)
        self.cross*=.98
        self.cross+=(h[:,:,None]*cross[:,None,:]).reshape(self.cross.shape)


def combine(message,weights):
    return (message[:,None,:]@weights)[:,0]


def route(p,r,t):
    # Each bank has shape batch, system, domain, sensor, feature.
    def avg(a,system):
        return a[:,system].mean(2)
    def deliver(v):
        return np.repeat(v.reshape(-1,4),12,axis=0)
    src=int(159<=t<255)
    return dict(Home=deliver(avg(p,0)),Effect=deliver(avg(p,src)[:,::-1]),
                Broken=deliver(avg(p,1)[:,::-1]),Raw=deliver(avg(r,src)[:,::-1]))
