"""Two continuously adapting memories. No assigned cue or content coordinates."""
import numpy as np
from pm8.hold import gate,write,trace

def times(v,x):
    return np.einsum('...dp,...p->...d',v,x)

class Mixed:
    def __init__(self,V):
        self.v=V.copy()
        shape=V.shape[:-2]
        self.h=np.zeros(shape+(2,))
        self.w=np.zeros(shape+(V.shape[-1]-2,))
        self.w[...,0]=-1
        self.e=np.zeros(self.h.shape+(self.w.shape[-1],))
        self.l=np.zeros(self.v.shape[:-2]+(self.v.shape[-1],))
        self.width=self.w.shape[-1]-1

    def issue(self,x,u):
        g=gate(self.w,x)
        z=times(self.v,u)
        self.e=trace(self.e,self.h,z,g,x)
        self.l=write(self.l,u,g)
        self.h=write(self.h,z,g)
        return g

    def learn(self,r,e,l):
        r=np.clip(r,-3.,3.)
        self.w+=.075*np.sqrt(8/self.width)*np.einsum('...dp,...d->...p',e,r)
        self.v+=(.2/self.width)*r[...,None]*l[...,None,:]
        np.clip(self.w,-10,10,out=self.w)
        np.clip(self.v,-3,3,out=self.v)

class Pair:
    """Independent copies in columns Stack, Chain, Brief, Fixed, Parallel and One."""
    def __init__(self,v):
        m=len(v)
        self.lower=Mixed(np.repeat(v[:,0,None],5,axis=1))
        self.upper=Mixed(np.repeat(v[:,1,None],6,axis=1))
        self.upper.v[:,:4,:,-2:]=np.eye(2)
        self.upper.v[:,1,:,:-2]=0
        self.E=np.zeros_like(self.lower.e[:,:2])
        self.L=np.zeros_like(self.lower.l[:,:2])
        self.inp=np.zeros((m,6,v.shape[-1]))

    def keep(self):
        top=self.upper
        self.old=tuple(a[:,0].copy() for a in (top.w,top.v,top.h))

    def issue(self,x):
        bot,top=self.lower,self.upper
        self.inp[:,:,:-2]=x[:,None]
        self.inp[:,:,-2:]=0
        f=bot.issue(x[:,None],self.inp[:,:5])
        self.inp[:,:4,-2:]=bot.h[:,:4]
        s=top.issue(x[:,None],self.inp)
        self.E=write(self.E,bot.e[:,:2],s[:,:2,None])
        self.L=write(self.L,bot.l[:,:2],s[:,:2])
        self.s=s
        out=top.h.copy()
        out[:,4]=(out[:,4]+bot.h[:,4])/np.sqrt(2)
        cut=top.h[:,0]-s[:,0,None]*times(top.v[:,0,:,-2:],bot.h[:,0])
        old=out[:,0]
        if hasattr(self,'old'):
            w,v,h=self.old
            h[:]=write(h,times(v,self.inp[:,0]),gate(w,x))
            old=h
        self.out=out
        return out,cut,old,f,s

    def learn(self,y):
        bot,top=self.lower,self.upper
        r=y[:,None]-self.out
        r[:,4]/=np.sqrt(2)
        b=r[:,:5].copy()
        b[:,:3]=np.einsum('nmdk,nmd->nmk',top.v[:,:3,:,-2:],r[:,:3])
        b[:,2]*=self.s[:,2,None]
        b[:,3]=0
        e=bot.e.copy();l=bot.l.copy()
        e[:,:2]=self.E;l[:,:2]=self.L
        bot.learn(b,e,l)
        top.learn(r,top.e,top.l)
        top.v[:,1,:,:-2]=0
