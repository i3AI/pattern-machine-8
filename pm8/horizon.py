"""Block forecasts and local updates. Each row of a batch is a separate learner."""
import numpy as np
from pm8.affiliation import dot, infer, sensitivity, update, outer

def contract(weights,history):
    return np.einsum('n...k,nk->n...',weights,history).clip(-2,2)


class Clock:
    """One history of actual messages, separate weights for each objective."""
    def __init__(self,n):
        self.history=np.zeros((n,32))
        self.shared=np.zeros((n,4,2,32))
        self.joint=np.zeros_like(self.shared)
        self.direct=np.zeros((n,4,2,4,2,32))
        self.previous=np.zeros((n,4,2))
        self.frozen=None

    def issue(self):
        shared=contract(self.shared,self.history)
        frozen=shared if self.frozen is None else contract(self.frozen,self.history)
        copy=np.broadcast_to(self.history[:,None,:2],shared.shape)
        packets=np.stack([shared,contract(self.joint,self.history),frozen,copy,self.previous],axis=2)
        self.previous=shared
        return packets,contract(self.direct,self.history)

    def resolve(self,measured,pred,joint_error,which,direct_error):
        # No label of a later block is present when issue() is called.
        n=len(measured)
        h=self.history
        step=.16*h/(1+dot(h,h)[:,None])
        for weights,err in [(self.shared,measured-pred),(self.joint,joint_error)]:
            weights[:]=(weights+err[...,None]*step[:,None,None,:]).clip(-2,2)
        i,j=np.arange(n)[:,None],np.arange(4)
        w=self.direct[i,j,which]
        # Each x has unit norm, so ||x outer h||^2 = ||h||^2.
        self.direct[i,j,which]=(w+direct_error[...,None]*step[:,None,None,None,:]).clip(-2,2)
        self.history=np.column_stack([measured[:,::-1].reshape(n,8),h[:,:24]])


class Readers:
    def __init__(self,initial):
        self.w=initial.copy()
        self.u=np.zeros_like(initial[...,0,:])
        self.old=None

    def capture(self):
        self.old=self.u[:,[0,2]].copy(),self.w[:,[0,2]].copy()

    def blind(self,x,packets,direct):
        # Receives x for the two endpoint probes only. No current outcomes.
        u=dot(self.u[:,[0,2]],x)
        h=sensitivity(self.w[:,[0,2]],x)
        answer=u[:,:,None,:]+np.einsum('neki,nmi->nemk',h,packets)
        before=answer[:,:,0] if self.old is None else (
            dot(self.old[0],x)+dot(sensitivity(self.old[1],x),packets[:,None,None,0]))
        return np.concatenate([answer,(u+dot(x,direct))[:,:,None],before[:,:,None],u[:,:,None]],axis=2)

    def observe(self,x,y,active,source_b,joint,direct):
        # Supplied measurements have only two groups, B then the active endpoint.
        i=np.arange(len(x))
        j=i[:,None]
        index=np.column_stack([np.ones(len(x),int),active*2])
        h=sensitivity(self.w[j,index],x)
        u=dot(self.u[j,index],x)
        r=y-u
        states=infer(h,r)
        innovation=r-dot(h,joint[:,None,None,:])
        e=np.einsum('ngk,ngki->ni',innovation,h)/(.25+(h*h).sum((1,2,3))[:,None])
        delta=(r[:,1]-dot(x[:,1],direct[i,active]))[...,None]*x[:,1]
        source=(~source_b).astype(int)
        dest=1-source
        code=states[i,source]
        err=r[i,dest]-dot(h[i,dest],code[:,None])
        target=index[i,dest]
        weights=self.w[i,target].reshape(len(i),4,4)
        self.w[i,target]=update(weights,outer(code,x[i,dest]),err).reshape(len(i),4,2,2)
        self.u[j,index]=update(self.u[j,index],x,r,.02)
        return states[:,0],e,delta
