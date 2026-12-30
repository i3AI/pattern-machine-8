"""One relevance operation repeated across two clocks with delayed local credit."""
from collections import deque
import numpy as np
from pm8.message import Message
from pm8.relevance import apply,coincidence,fit_weights,combine
from pm8.unit import quant,bias,features,ridge

WIDTH=6


def window(x):
    return x[np.arange(WIDTH-1,len(x))[:,None]-np.arange(WIDTH)]


class Level:
    def __init__(self):
        self.encoder=Message()
        self.fit_history=deque(maxlen=4)
        self.reader=None

    def weights(self,q):
        if self.reader is None:
            return np.full((len(q),WIDTH),1/WIDTH)
        return bias(self.encoder.emit(features(q)))@self.reader

    def update(self,q,values,target):
        self.fit_history.append((q.copy(),values.copy(),target.copy()))
        cues,x,y=(np.concatenate(a) for a in zip(*self.fit_history))
        f=features(cues)
        self.encoder.update(f,coincidence(x,y))
        self.reader=fit_weights(bias(self.encoder.emit(f)),x,y)

    def snapshot(self):
        mu,matrix=self.encoder.transform
        return np.concatenate((mu,matrix.ravel(),self.reader.ravel()))


def feedback(outcome,weights,rule):
    if rule=='broadcast':
        weights=np.ones_like(weights)
    elif rule=='misrouted':
        weights=np.roll(weights,1,axis=1)
    count=len(weights)-WIDTH+1
    sums=sum(outcome[j:j+count]*weights[j:j+count,j,None] for j in range(WIDTH))
    return quant(sums/max(np.sqrt((sums**2).mean()),1e-8))


class Cascade:
    def __init__(self):
        self.lower=Level()
        self.upper=Level()
        self.past=None

    def predict(self,lo,hi,values):
        a=self.lower.weights(lo)
        b=self.upper.weights(hi)
        emitted=quant(apply(a,values))
        if self.past is None:
            self.past=np.zeros((WIDTH-1,values.shape[-1]))
        history=window(np.vstack((self.past,emitted)))
        self.past=emitted[-(WIDTH-1):].copy()
        return apply(b,history),history,a,b

    def update(self,lo,hi,values,history,b,outcome,rule,privileged=None):
        n=len(b)-WIDTH+1
        target=quant(privileged[:n]) if rule=='taught' else feedback(outcome,b,rule)
        skip=WIDTH-1 if self.upper.reader is None else 0
        self.lower.update(lo[:n],values[:n],target)
        self.upper.update(hi[skip:],history[skip:],outcome[skip:])
        return target


def whitened(q):
    f=bias(features(q))
    eig,v=np.linalg.eigh(f.T@f/len(q))
    w=(v/np.sqrt(eig+.001))@v.T
    return f@w,w


def joint_models(lo,hi,x,y):
    """Joint rank-one fit, and a cue-blind linear regression across the same histories."""
    l,lmap=whitened(lo)
    u,umap=whitened(hi)
    future=np.arange(len(x)-WIDTH+1)[:,None]+np.arange(WIDTH)
    left=combine(l[:len(future)],x[:len(future)])
    right=(u[future].transpose(0,2,1)[:,None,:,:]*y[future].transpose(0,2,1)[:,:,None,:])
    cross=left.T@right.reshape(len(left),-1)/len(left)
    a,_,b=np.linalg.svd(cross,full_matrices=False)
    low=lmap@a[:,0].reshape(-1,WIDTH)
    high=umap@b[0].reshape(-1,WIDTH)
    hidden=apply(bias(features(lo))@low,x)
    pred=apply(bias(features(hi[WIDTH-1:]))@high,window(hidden))
    gain=(pred*y[WIDTH-1:]).sum()/max((pred**2).sum(),1e-9)
    design=window(x).transpose(0,3,1,2).reshape(-1,WIDTH**2)
    base=ridge(design,y[WIDTH-1:].reshape(-1))
    return low,high*gain,base
