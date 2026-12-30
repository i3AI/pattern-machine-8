"""Receiver-local fits for three leased streams, one used for exploration."""
import numpy as np


def fit(g):
    d=g.shape[-1]-1
    return np.linalg.solve(g[...,:d,:d]+np.eye(d),g[...,:d,d:])[...,0]


def patch(g):
    # Subtract an own-history fit using just the same exposures.
    w=fit(g)
    own=g[...,:5,:5]
    w[...,:5]-=np.linalg.solve(own+np.eye(5),g[...,:5,9:])[...,0]
    return w


def predict(x,other,local,correction):
    """x: receiver, time, 5. other: receiver, contact, time, 4."""
    base=(x@local[...,None])[...,0]
    change=(x@correction[...,:5].swapaxes(-1,-2)).swapaxes(-1,-2)
    change+=(other@correction[...,5:,None])[...,0]
    return base,change


class Receivers:
    def __init__(self,priority,slots=12):
        m=len(priority)
        self.row=np.arange(m)[:,None]
        self.priority=priority
        self.private=np.zeros((m,6,6))
        self.stats=np.zeros((m,slots,10,10))
        self.score=np.zeros((m,slots))
        self.last=np.full((m,slots),-1)
        self.fixed=None

    def choose(self):
        if self.fixed is not None:return self.fixed
        p=self.priority
        i=self.row
        order=np.argsort(-self.score[i,p],axis=1,kind='stable')
        keep=p[i,order[:,:2]]
        age=self.last[i,p].copy()
        age[i,order[:,:2]]=np.iinfo(int).max
        probe=p[i,age.argmin(1)[:,None]]
        return np.column_stack((keep,probe))

    def weights(self,contacts):
        return fit(self.private),patch(self.stats[self.row,contacts])

    def resolve(self,t,c,x,z,y,base,change):
        i=self.row
        residual=y-base
        gain=(change*(2*residual[:,None]-change)).mean(-1)
        self.score*=.95
        self.score[i,c]=.5*(self.score[i,c]+gain)
        self.last[i,c]=t
        own=np.concatenate((x,y[...,None]),axis=-1)
        self.private=.8*self.private+own.swapaxes(-1,-2)@own
        samples=np.concatenate((np.broadcast_to(x[:,None],(*z.shape[:-1],5)),
                                z,np.broadcast_to(y[:,None,:,None],(*z.shape[:-1],1))),axis=-1)
        self.stats[i,c]=.8*self.stats[i,c]+samples.swapaxes(-1,-2)@samples
