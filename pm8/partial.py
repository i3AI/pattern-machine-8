"""Online two-observation training, with batched independent lives and temporal controls."""
import numpy as np
from pm8.affiliation import dot,sensitivity,update,outer


def innovation(h,r,p):
    return h*((r-dot(h,p))/(.25+dot(h,h)))[...,None]


def message(h,r):
    return (h*(r/(.25+dot(h,h)))[...,None]).clip(-2,2)


class Sparse:
    def __init__(self,w):
        n=len(w)
        self.i=np.arange(n)
        self.w=w.reshape(n,12,2,2).copy()
        self.u=np.zeros((n,12,2))
        self.theta=np.zeros((n,5,8,32))
        self.history=np.zeros((n,5,32))
        self.ring=np.zeros((n,5,64,2))
        self.previous=np.zeros((n,4,2))
        self.old=None

    def checkpoint(self):
        n=len(self.i)
        return np.concatenate([x.reshape(n,-1) for x in
            (self.u,self.w,self.theta,self.history,self.previous,self.ring)],axis=1)

    def capture(self):
        self.old=self.u.copy(),self.w.copy()

    def issue(self,t):
        n=len(self.i)
        self.slot=(t//4)%64
        sums=self.ring.sum(2)
        self.g=(sums[:,:,0]/(.25+sums[:,:,1])).clip(0,1)
        self.ring[:,:,self.slot]=0
        packet=np.einsum('nmkd,nmd->nmk',self.theta,self.history).clip(-2,2)
        self.p=packet.reshape(n,5,4,2)
        self.errors=np.empty_like(self.p)
        self.next=np.empty_like(self.p)

    def observe_early(self,j,b,x,y):
        h=sensitivity(self.w[self.i,b],x)
        r=y-dot(self.u[self.i,b],x)
        raw=self.p[:,:,j]
        f=self.g[...,None]*raw
        s=(f+innovation(h[:,None],r[:,None],f)).clip(-2,2)
        m=message(h,r)
        wait=self.previous[:,j]
        late=(wait+innovation(h,r,wait)).clip(-2,2)
        self.previous[:,j]=f[:,0]
        self.next[:,:,j]=m[:,None]
        self.next[:,1:3,j]=s[:,1:3]
        self.errors[:,:,j]=innovation(h[:,None],r[:,None],raw)
        self.errors[:,2,j]=s[:,2]-raw[:,2]
        self.errors[:,3,j]=m-raw[:,3]
        z=dot(raw,h[:,None])
        self.ring[:,:,self.slot]+=np.stack([z*r[:,None],z*z],-1)
        self.early=(b,x,h,r,m)
        return np.concatenate([s,np.stack([m,f[:,0],s[:,0],late,np.zeros_like(r[:,None]*h)],1)],1)

    def read(self,x,states):
        # This function is read-only. Evaluation inputs never enter either update.
        idx=[0,1,2,3,8,9,10,11]
        def maps(u,w):
            return dot(u[:,idx],x),sensitivity(w[:,idx],x)
        local,h=maps(self.u,self.w)
        out=local[:,None]+states@h.transpose(0,2,1)
        if self.old is not None:
            u0,h0=maps(*self.old)
            out[:,7]=u0+dot(h0,states[:,0,None])
        return out.reshape(len(x),10,2,4).transpose(0,2,1,3)

    def resolve(self,j,a,x,y,from_b):
        i=self.i
        b,xb,hb,rb,m=self.early
        h=sensitivity(self.w[i,a],x)
        r=y-dot(self.u[i,a],x)
        self.errors[:,4,j]=innovation(h,r,self.p[:,4,j])
        target=np.where(from_b,a,b)
        state=np.where(from_b[:,None],m,message(h,r))
        xt=np.where(from_b[:,None],x,xb)
        err=np.where(from_b,r-dot(h,state),rb-dot(hb,state))
        self.w[i,target]=update(self.w[i,target].reshape(len(i),4),outer(state,xt[:,None])[:,0],err).reshape(-1,2,2)
        self.u[i,a]=update(self.u[i,a],x,r,.02)
        self.u[i,b]=update(self.u[i,b],xb,rb,.02)
        if j==3:
            history=self.history
            step=.16*history/(1+dot(history,history))[...,None]
            error=self.errors.reshape(len(i),5,8)
            self.theta=(self.theta+error[...,None]*step[:,:,None]).clip(-2,2)
            self.history=np.concatenate([self.next[:,:,::-1].reshape(len(i),5,8),history[:,:,:24]],2)
