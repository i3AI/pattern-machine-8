"""Use the command rows of a local forecast as a projection for a second learner."""
import numpy as np
from pm8.substitute import Bank

MODELS=['Joint','Difference','Direct','Joint Noise','Difference Noise','Direct Noise','Hold','Known','Idle']

def project(x,b):
    return (b@x[...,None])[...,0]

class Movement:
    def __init__(self,m,d):
        self.m,self.d=m,d
        self.lower=[Bank(m*2,p,d) for p in (4*d,d,d)]
        self.reader=Bank(m*9,d,d)
        self.b=np.zeros((m,9,d,d))
        self.past=np.zeros((2,m,9,d))
        self.records=[]

    def issue(self,x,test,goal,random,practice):
        z=project(x,self.b)
        w=self.reader.w.reshape(self.m,9,self.d+1,self.d)
        f=lambda a: w[:,:,0]+(a[...,None,:]@w[:,:,1:])[...,0,:]
        p=f(z)
        common=f(project(test[:,None,:],self.b))
        if practice:
            u=np.broadcast_to(random[:,None,:],x.shape)
        else:
            err=project(goal[:,None]-p,w[:,:,1:])
            u=.45*np.clip(err,-1,1)
            u[:,3:6]+=random[:,None]
        self.records.append((x,u,z,self.past))
        self.past=np.stack((x,u))
        return u,p,common

    def learn(self,following,y):
        m,d=self.m,self.d
        x,u,z,h=[np.stack(a) for a in zip(*self.records)]
        n=len(x)
        nxt=np.concatenate((x[1:],following[None]))
        def pair(a,i):
            return a[:,:,i:6:3].transpose(1,2,0,3).reshape(2*m,n,-1)
        for i,fit in enumerate(self.lower):
            a=np.concatenate((x,h[:,0],h[:,1],u),axis=-1) if i==0 else u
            fit.observe(pair(a,i),pair(nxt-x if i==1 else nxt,i))
            self.b[:,i:6:3]=fit.w[:,-d:].reshape(m,2,d,d)
        if y is not None:
            self.b[:,6]=self.b[:,0]
            shape=lambda a:a.transpose(1,2,0,3).reshape(9*m,n,d)
            teach=shape(y).copy()
            teach[8::9]=0
            self.reader.observe(shape(z),teach)
        self.records.clear()
