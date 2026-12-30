"""Many private copies of the 060 local predictor, and a one-contact listener."""
import numpy as np
from pm8.motor import BlockFit

class Bank:
    """Vectorized BlockFit. No cross-instance inputs or statistics."""
    def __init__(self,count,p,q):
        self.p=p+1
        self.stats=np.zeros((count,p+1,p+1+q))
        self.w=np.zeros((count,p+1,q))

    def __call__(self,x):
        return x@self.w[:,1:]+self.w[:,:1]

    def observe(self,x,y):
        a=np.concatenate((np.ones_like(x[:,:,:1]),x),axis=-1)
        self.stats=.9*self.stats+a.transpose(0,2,1)@np.concatenate((a,y),axis=-1)
        self.w=np.linalg.solve(self.stats[:,:,:self.p]+np.eye(self.p),self.stats[:,:,self.p:])


class Teachers:
    def __init__(self,count,p,n):
        self.level=Bank(count,n,n)
        self.effect=Bank(count,p,n)
        self.time=Bank(count,n,n)
        self.back=Bank(count,n,p)
        self.correction=Bank(count,p,n)
        self.last=np.zeros((count,1,n))

    def issue(self,x,mask):
        z=self.effect(x)
        h=np.concatenate((self.last,z[:,:-1]),axis=1)
        f=self.time(h)
        delta=(x-self.back(f))*mask
        self.last=z[:,-1:].copy()
        self.record=(x,z,h,f,delta)
        return f+self.correction(delta),z

    def observe(self,prev,y,b,a):
        x,z,h,f,delta=self.record
        self.time.observe(h,z)
        self.back.observe(z,x)
        self.correction.observe(delta,z-f)
        self.effect.observe(x,z+a*(y-b-a*z))
        self.level.observe(prev,y-a*z)


def recruit(x,z,contacts):
    """Only the selected rows enter the local bank, in arrival order."""
    chosen=x[contacts,np.arange(len(contacts))]
    idx=contacts.argsort(kind='stable').reshape(len(x),-1)
    u,v=chosen[idx],z[idx]
    learner=Bank(len(x),x.shape[2],z.shape[1])
    loss=[]
    for j in range(0,u.shape[1],16):
        inp,target=u[:,j:j+16],v[:,j:j+16]
        if j:loss.append(((learner(inp)-target)**2).mean((1,2)))
        learner.observe(inp,target)
    return np.mean(loss,axis=0),learner
