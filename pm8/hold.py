"""Private eligibility per input weight. First axes index independent streams and policies."""
import numpy as np

def gate(w,x):
    return 1/(1+np.exp(-(x*w).sum(-1)))

def write(h,v,g):
    return h+g[...,None]*(v-h)

def trace(e,h,v,g,x):
    fresh=(v-h)[...,None]*x[...,None,:]
    return (1-g)[...,None,None]*(e+g[...,None,None]*fresh)

def adjust(w,e,r,d):
    return np.clip(w+.15*(r[...,None]*e).sum(-2)/d,-10,10)

def weights(w):
    # Row j evaluates one stream. Slot 0 learns here, slot 1 learns on its partner.
    pair=np.stack([w,w[np.arange(len(w))^1]],axis=1)
    out=pair[:,:,[0,1,2,3,0,0]]
    out[:,:,4]=0
    out[:,:,4,0]=-np.log(3)
    out[:,:,5,1:]*=-1
    return out

class Unit:
    def __init__(self,n):
        self.w=np.zeros((n,4,5))
        self.w[:,:,0]=-1
        self.h=np.zeros((n,2,6,2))
        self.e=np.zeros((n,4,2,5))

    def arrive(self,v,x,policy,active=None):
        g=gate(policy,x[:,None,None,:])
        if active is not None:g*=active[:,None,None]
        if active is None:self.e[:,2]=0
        else:self.e[active,2]=0
        self.e=trace(self.e,self.h[:,0,:4],v[:,0,:4],g[:,0,:4],x[:,None])
        self.h=write(self.h,v,g)
        return g

    def learn(self,r,d):
        self.w=adjust(self.w,self.e,r,d)
        self.w[:,3,1:]=0

class LocalReturn:
    """Two units per stream. The fast unit owns both its trace and its retained copy."""
    def __init__(self,n):
        self.w=np.zeros((n,5))
        self.w[:,0]=-1
        self.h=np.zeros((n,2,2))
        self.e=np.zeros((n,2,5))
        self.retained=None

    def arrive(self,x,v,active):
        pair=np.arange(len(x))^1
        g=np.stack([gate(self.w,x),gate(self.w[pair],x)],1)*active[:,None]
        self.e=trace(self.e,self.h[:,0],v[:,0],g[:,0],x)
        self.h=write(self.h,v,g)
        return g

    def teach(self,error,d,amount=None):
        sensitivity=self.e
        if amount is not None:
            if self.retained is None:self.retained=np.zeros_like(self.e)
            self.retained+=amount[:,None,None]*(self.e-self.retained)
            sensitivity=self.retained
        self.w=adjust(self.w,sensitivity,error,d)
