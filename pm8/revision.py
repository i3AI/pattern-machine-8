"""One update per observed transition. Each candidate sees only its own sensed outcome."""
import numpy as np
from pm8.handoff import project,Bank,rows,decide,calibrate,channel

NAMES=['Revised','Own','Force','Prior','Fixed','Hard','Pair','Known','Global','Idle']
M=len(NAMES)
R=NAMES.index('Pair')

def initialize(z,v,basis):
    # z begins one tick before the first command and ends at the last outcome.
    n,t,d=v.shape
    hist=np.concatenate((z[:,1:-1],z[:,:-2],v),axis=-1)
    pooled=Bank(n,3*d,d)
    pooled.observe(hist,z[:,2:])
    residual=z[:,2:]-pooled(hist)
    packet=v.reshape(n,t//8,8,d).swapaxes(-2,-1)@residual.reshape(n,t//8,8,d)/8
    flat=packet.reshape(n,t//8,-1)
    centered=flat-flat.mean(1,keepdims=True)
    axis=np.linalg.svd(centered,full_matrices=False)[2][:,0]
    sign=np.where(centered@axis[...,None]>=0,1.,-1.)
    design=np.concatenate((hist,v*sign.repeat(8,axis=1)),axis=-1)
    initial=Bank(n,4*d,d)
    initial.observe(design,z[:,2:])
    width=np.count_nonzero(np.linalg.norm(basis,axis=1),axis=1)
    var=((z[:,2:]-initial(design))**2).sum(2).mean(1)/width.clip(1)
    return initial,axis,sign[...,0],var.clip(1e-6)

class Units:
    def __init__(self,z,v,basis):
        n,t,d=v.shape
        self.d=d
        first,self.axis,self.sign,self.var=initialize(z,v,basis)
        self.model=Bank(n*M,4*d,d)
        for arr,start in [(self.model.w,first.w),(self.model.stats,first.stats)]:
            arr.reshape(n,M,*arr.shape[1:])[:,:R]=start[:,None]
        self.b=np.zeros((n,R))
        self.peer=np.arange(n)^1
        self.r=np.zeros_like(self.b)
        self.product=np.zeros_like(self.b)
        self.log=[]
        self.w=self.model.w.reshape(n,M,4*d+1,d)
        self.fixed=first.w

    def context(self,receive,pair,known):
        a=self.r.copy()
        a[:,1]=0
        a[:,2]=np.sign(a[:,2])
        a*=receive[:,None]
        prior=.9*((1-np.abs(a))*self.b+a*self.b[self.peer])
        return np.column_stack((prior,pair,known,np.zeros((len(self.b),2))))

    def observe(self,history,v,h,center,change,next_code,practice):
        q=change[:,:R]
        evidence=((next_code[:,:R]-center[:,:R])*q).sum(2)/self.var[:,None]
        self.b=np.tanh(np.arctanh(h[:,:R])+evidence)
        self.b[:,5]=np.where(np.any(q[:,5]!=0,axis=-1),np.sign(self.b[:,5]),h[:,5])
        if practice:
            self.product+=self.b*self.b[self.peer]
        use=h.copy()
        use[:,:R]=self.b
        use[:,3]=h[:,3]
        self.log.append((np.concatenate((history,v,v*use[...,None]),axis=-1),next_code))
        if len(self.log)==32:
            x,y=(np.stack(a,axis=2).reshape(len(self.b)*M,32,-1) for a in zip(*self.log))
            self.model.observe(x,y)
            self.w=self.model.w.reshape(len(self.b),M,4*self.d+1,self.d)
            self.w[:,4]=self.fixed
            self.log.clear()
