"""A slow unit forecasts the coefficients of a fast residual predictor."""
import numpy as np


def local_effect(history,target,fast):
    mean=history.mean(-2)
    centered=history-mean[...,None,:]
    residual=target-fast
    values=np.stack([residual,target],axis=-1)
    values-=values.mean(-2,keepdims=True)
    trans=centered.swapaxes(-1,-2)
    fit=np.linalg.solve(trans@centered+np.eye(4),trans@values)
    return mean,residual.mean(-1),fit[...,0],fit[...,1]


class Forecast:
    def __init__(self,n,width):
        self.gram=np.zeros((n,width+1,width+1))
        self.cross=np.zeros((n,width+1,4))

    def predict(self,context):
        self.row=np.column_stack([np.ones(len(context)),context])
        weights=np.linalg.solve(self.gram+np.eye(self.gram.shape[1]),self.cross)
        return (self.row[:,None]@weights)[:,0]

    def observe(self,outcome):
        self.gram=.98*self.gram+self.row[:,:,None]*self.row[:,None,:]
        self.cross=.98*self.cross+self.row[:,:,None]*outcome[:,None,:]


def messages(p,r):
    # batch, system, domain, sensor, coefficient
    home=np.broadcast_to(p[:,0].mean(2,keepdims=True),p[:,0].shape)
    spread=lambda v:np.broadcast_to(v[:,::-1],home.shape)
    return dict(Self=p[:,0],Home=home,Across=home[:,::-1],
                One=spread(p[:,0,:,:1]),Broken=spread(p[:,1].mean(2,keepdims=True)),
                Raw=spread(r[:,0].mean(2,keepdims=True)))
