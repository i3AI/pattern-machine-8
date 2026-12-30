"""Select movements for repeatable external consequences, then act in the selected basis."""
import numpy as np
from pm8.substitute import Bank
from pm8.complete import project,rows

NAMES=['Effects','First','Random','Wide','Raw','Known','Idle']
K=len(NAMES)

def choose(u,delta):
    n=len(u)//2
    fit=Bank(1,u.shape[-1],delta.shape[-1])
    fit.observe(u[None,:n],delta[None,:n])
    left,s,right=np.linalg.svd(fit.w[0,1:],full_matrices=False)
    prediction=(u[n:]@left)*s
    actual=delta[n:]@right.T
    gain=(actual**2-(actual-prediction)**2).mean(0)
    return left[:,gain>0],gain

def select(u,x,y,random,known):
    p=u.shape[-1]
    effects,gain=choose(u,np.diff(x,axis=0))
    first,benefit=choose(u,np.diff(y,axis=0))
    bases=[effects,first,random[:,:effects.shape[1]],np.eye(p),np.eye(p),known,np.empty((p,0))]
    packed=np.zeros((K,p,p))
    for i,v in enumerate(bases):packed[i,:,:v.shape[1]]=v
    return packed,gain,benefit

class Skills:
    def __init__(self,basis):
        self.basis=basis
        m,k,p,_=basis.shape
        self.m,self.p=m,p
        self.effect=Bank(m*k,p,p)
        self.time=Bank(m*k*p,3,1)
        self.readers=[Bank(m*k,p,4) for _ in range(2)]
        self.hist=np.zeros((m,k,p,3))
        self.log=[]

    def weights(self):
        return np.stack([r.w.reshape(self.m,K,self.p+1,4) for r in self.readers],axis=2)

    def issue(self,x,mask,goals,random,joint,w):
        p=self.p
        b=self.effect.w[:,1:].reshape(self.m,K,p,p)
        z=project(x,b)
        z[:,4]=x[:,4]
        forecast=self.time(self.hist.reshape(-1,1,3)).reshape(z.shape).clip(-4,4)
        full=mask.all(-1)
        z[~full]=(.5*(z[~full]+forecast[~full])).clip(-4,4)
        pred=rows(z[:,:,None],w[:,:,:,1:])+w[:,:,:,0]
        if random is not None:
            u=np.broadcast_to(random[:,None],z.shape)
        else:
            err=project(goals[:,None]-pred,w[:,:,:,1:])
            total=err[:,:,0]+err[:,:,1]*joint
            u=project(total,self.basis)
            u[:,4]=project(total[:,4],b[:,4])
            u*=.45/np.maximum(1,np.linalg.norm(u,axis=2,keepdims=True)/np.sqrt(8))
        v=rows(u,self.basis)
        self.log.append((x,v,z,self.hist,full))
        last=v.copy()
        last[:,4]=rows(v[:,4],b[:,4])
        self.hist=np.stack([z,self.hist[...,0],last],axis=-1)
        return pred,u,z,forecast

    def learn(self,following,panel,index):
        m,p=self.m,self.p
        x,v,z,h,full=[np.stack(a,axis=1) for a in zip(*self.log)]
        self.log.clear()
        n=x.shape[1]
        if panel is not None:
            pack=lambda a:a.swapaxes(1,2).reshape(m*K,n,-1)
            target=pack(panel).copy();target[K-1::K]=0
            self.readers[index].observe(pack(z),target)
        diff=np.diff(x,axis=1,append=following[:,None])
        pairs=full & np.column_stack((full[:,1:],np.ones(m,bool)))
        def complete(a):
            good=a[pairs].reshape(m,-1,K,p)
            return good.swapaxes(1,2).reshape(m*K,-1,p)
        self.effect.observe(complete(v),complete(diff))
        triples=full[:,2:] & full[:,1:-1] & full[:,:-2]
        feat=np.concatenate((np.ones_like(h[:,2:,:,:,:1]),h[:,2:]),axis=-1)
        feat*=triples[:,:,None,None,None]
        a=feat.transpose(0,2,3,1,4).reshape(-1,n-2,4)
        target=z[:,2:].transpose(0,2,3,1).reshape(-1,n-2,1)
        fit=self.time
        fit.stats=.9*fit.stats+a.swapaxes(1,2)@np.concatenate((a,target),axis=2)
        fit.w=np.linalg.solve(fit.stats[:,:,:4]+np.eye(4),fit.stats[:,:,4:])
