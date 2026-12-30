"""Compare parallel histories using only outcomes available before the query."""
from collections import deque
import numpy as np
from pm8.cascade import window, WIDTH
from pm8.scale import RegulatedCascade
from pm8.relevance import apply
from pm8.unit import quant,ridge,features,bias

SPAN=12


def preceding(x,tail):
    # The sum ending just BEFORE each row, also valid at a refit boundary.
    history=np.concatenate((tail,x))
    cs=np.cumsum(np.concatenate((np.zeros_like(x[:1]),history)),axis=0)
    return cs[SPAN:-1]-cs[:-SPAN-1],history[-SPAN:].copy()


def design(codes,h):
    values=h.reshape(len(h),WIDTH**2,-1).transpose(0,2,1)
    return (codes[:,None,:,None]*values[:,:,None,:]).reshape(-1,3*WIDTH**2)


class Alignment:
    def __init__(self,policy):
        self.policy=policy
        self.model=RegulatedCascade('weight')
        self.buffer=deque(maxlen=4)
        self.flat=None

    def reset(self,dim):
        self.candidates=np.zeros((WIDTH-1,WIDTH,dim))
        self.issued=np.zeros((WIDTH-1,dim))
        self.costs=np.zeros((SPAN,WIDTH))
        self.moments=np.zeros((SPAN,WIDTH,WIDTH+1))

    def soft(self,proposal,y):
        cross=proposal@np.concatenate((proposal,y[:,None]),1).transpose(0,2,1)
        total,self.moments=preceding(cross,self.moments)
        coef=np.linalg.solve(total[:,:,:WIDTH]+.1*np.eye(WIDTH),total[:,:,WIDTH:])[:,:,0]
        return apply(coef,proposal)

    def block(self,lo,hi,x,y,given,update=True):
        # Vectorized causal replay. Provisional forecasts never depend on choices.
        n,_,_,dim=x.shape
        rows=np.arange(n)
        model=self.model
        a=model.lower.weights(lo.reshape(-1,6)).reshape(n,WIDTH,WIDTH)
        b=model.upper.weights(hi)
        z=quant(np.einsum('npa,npad->npd',a,x))
        history=window(np.concatenate((self.candidates,z)))
        self.candidates=z[-5:].copy()
        proposal=np.einsum('na,napd->npd',b,history)
        if given is None:
            cost,self.costs=preceding(((proposal-y[:,None])**2).mean(-1),self.costs)
            phase=(cost.argmin(1)+int(self.policy=='rotated'))%WIDTH
        else:
            phase=given
        chosen=z[rows,phase]
        actual=window(np.concatenate((self.issued,chosen)))
        self.issued=chosen[-5:].copy()
        result=dict(pred=apply(b,actual),phase=phase,actual=actual)
        if self.policy in ('search','random'):
            if self.flat is None:
                result['flat']=np.zeros_like(y)
            else:
                codes=bias(model.upper.encoder.emit(features(hi)))
                result['flat']=(design(codes,history)@self.flat).reshape(n,dim)
            if update:
                skip=5 if not self.buffer else 0
                self.buffer.append((hi[skip:],history[skip:],y[skip:]))
        if self.policy=='search':
            result.update(soft=self.soft(proposal,y),proposal=proposal)
        if update:
            gain,ret=model.refit(lo[rows,phase],hi,x[rows,phase],actual,a[rows,phase],b,y)
            result.update(gain=gain,ret=ret,states=np.stack([model.lower.snapshot(),model.upper.snapshot()]))
            if self.buffer:
                cue,h,target=(np.concatenate(k) for k in zip(*self.buffer))
                codes=bias(model.upper.encoder.emit(features(cue)))
                self.flat=ridge(design(codes,h),target.reshape(-1))
                result['coef']=self.flat
        return result
