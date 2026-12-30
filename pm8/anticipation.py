"""Send a learned expectation to the message selector and retain an independent fallback."""
import numpy as np
from pm8.unit import features,bias,quant,ridge
from pm8.message import Message

HORIZON=96


def teachers(proposals,y):
    error=((proposals-y[:,None])**2).mean(2)
    losses=np.lib.stride_tricks.sliding_window_view(error[5:],12,axis=0).sum(-1)
    return losses.argmin(1)


class Anticipator:
    def __init__(self):
        self.unit=Message()

    def fit(self,obs,labels):
        x=features(obs)
        target=np.eye(6)[labels]
        self.unit.update(x,target)
        self.reader=ridge(bias(self.unit.emit(x)),target)
        mu,w=self.unit.transform
        return np.r_[mu,w.ravel(),self.reader.ravel()]


def address(state,obs):
    f=features(obs)
    n=f.shape[1]
    z=quant((f-state[:n])@state[n:3*n].reshape(n,2))
    return (bias(z)@state[-18:].reshape(3,6)).argmax(1)


def gate(p,s,y,tail):
    delta=((p-y)**2-(s-y)**2).mean(1)
    losses=np.r_[tail,delta]
    past=np.lib.stride_tricks.sliding_window_view(losses,HORIZON)[:-1].sum(1)
    return past<0,delta[-HORIZON:],past


def choose(z,upper,lag):
    values=z[np.arange(len(z)),lag]
    pred=np.zeros_like(values)
    for j in range(6):
        pred[j:]+=upper[j:,j,None]*values[:len(values)-j]
    return pred


def direct(obs,z,upper,geometry):
    if geometry:
        angles=np.arctan2(obs[:,1::2],obs[:,::2])
        theta=(angles[:,1:]-angles[:,:1])*np.arange(1,4)
        f=bias(np.column_stack([np.sin(theta),np.cos(theta)]))
    else:
        f=bias(features(obs))
    n,_,d=z.shape
    # A row describes every candidate at every age, weighted by issued upper weights.
    x=(z.transpose(0,2,1)[:,:,:,None]*f[:,None,None,:]).reshape(n,d,-1)
    out=np.zeros_like(x)
    for j in range(6):
        out[j:]+=x[:n-j]*upper[j:,j,None,None]
    return out
