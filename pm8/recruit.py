"""Local admission by improvement on unseen transitions. No episode or setting inputs."""
import numpy as np
from pm8.synergy import Bank,choose,project,rows

NAMES=['Earn','Last','Clock','Recent','Pool','First','Known','Idle']
M=len(NAMES)
K=6

def practice(x,y,u):
    n,_,p=x.shape
    directions=[choose(v[:768],np.diff(a[:769],axis=0))[0] for a,v in zip(x,u)]
    d=max(1,max(q.shape[1] for q in directions))
    P=np.zeros((n,p,d))
    for i,q in enumerate(directions):P[i,:,:q.shape[1]]=q
    effect=Bank(n,d,p)
    reader=Bank(n,d,y.shape[-1])
    for t in range(768,1536,32):
        j=slice(t,t+32)
        code=x[:,j]@effect.w[:,1:].swapaxes(-1,-2)
        reader.observe(code,y[:,j])
        effect.observe(u[:,j]@P,x[:,t+1:t+33]-x[:,j])
    B=effect.w[:,1:]
    code=x[:,1535:]@B.swapaxes(1,2)
    v=u[:,1536:]@P
    history=np.concatenate((code[:,1:-1],code[:,:-2]),axis=-1)
    fit=Bank(n,3*d,d)
    fit.observe(np.concatenate((history,v),axis=-1),code[:,2:])
    f=fit.w[:,:1+2*d];initial=fit.w[:,1+2*d:]
    e=code[:,2:]-(history@f[:,1:]+f[:,:1])
    width=np.array([q.shape[1] for q in directions]).clip(1)
    var=((e-v@initial)**2).sum(2).mean(1)/width
    return P,B,reader.w,f,initial,var.clip(1e-6),v,e

def command(baseline,response,P,reader,goal):
    error=goal-(rows(baseline,reader[...,1:,:])+reader[...,0,:])
    step=project(project(project(error,reader[...,1:,:]),response),P)
    return step*(.45/np.maximum(1,np.linalg.norm(step,axis=-1,keepdims=True)/np.sqrt(goal.shape[-1])))

class Store:
    def __init__(self,initial,var,v,e):
        n,d,_=initial.shape
        self.n=n
        self.var=var[:,None,None]
        self.w=np.zeros((n,3,K,d,d))
        self.w[:,:,0]=initial[:,None]
        self.uses=np.zeros((n,3,K),int)
        self.prob=(np.arange(K)==0).astype(float)*np.ones_like(self.uses)
        self.count=np.ones((n,3),int)
        self.candidate=np.repeat(initial[:,None],5,axis=1)
        self.pool_g=v.swapaxes(1,2)@v
        self.pool_y=v.swapaxes(1,2)@e
        self.eye=np.eye(d)
        self.vi=np.zeros((n,5,128,d))
        self.ei=np.zeros_like(self.vi)
        self.gains=[]
        self.tick=0
        self.index=np.arange(n)[:,None],np.arange(3)[None,:]

    def select(self,known,first):
        self.slot=self.prob.argmax(2)
        choice=self.w[*self.index,self.slot]
        return np.concatenate((choice,self.candidate[:,3:5],first[:,None],known[:,None],np.zeros_like(first[:,None])),axis=1)

    def update(self,v,e):
        self.uses[*self.index,self.slot]+=1
        v,e=v[:,:5],e[:,:5]
        residual=e[:,:3,None]-rows(v[:,:3,None],self.w)
        loss=(residual**2).sum(-1)
        alt=((e[:,:3]-rows(v[:,:3],self.candidate[:,:3]))**2).sum(-1)
        self.gains.append(loss-alt[...,None])
        valid=np.arange(K)<self.count[...,None]
        logit=np.where(valid,np.log(self.prob.clip(1e-30))-loss/(2*self.var),-np.inf)
        likelihood=np.exp(logit-logit.max(2,keepdims=True))
        self.prob=.9*likelihood/likelihood.sum(2,keepdims=True)+.1*valid/self.count[...,None]
        j=self.tick%128
        self.vi[:,:,j]=v;self.ei[:,:,j]=e
        self.tick+=1
        if self.tick%32:return
        gain=np.stack(self.gains,0)
        passed=gain.mean(0)>2*gain.std(0,ddof=1)/np.sqrt(32)
        accept=(passed|~valid).all(2)
        accept[:,2]=True
        accept&=self.tick>=64
        cap=np.array([K,1,K])
        dest=np.where(self.count<cap,self.count,np.where(valid,self.uses,np.inf).argmin(2))
        a,b=np.nonzero(accept)
        l=dest[a,b]
        self.w[a,b,l]=self.candidate[a,b]
        self.uses[a,b,l]=0
        self.count=np.minimum(cap,self.count+accept)
        size=self.count[a,b,None]
        other=.1/np.maximum(1,size-1)
        self.prob[a,b]=other*(np.arange(K)<size)
        self.prob[a,b,l]=np.where(size[:,0]==1,1.,.9)
        self.gains.clear()
        q=self.vi[:,:,j-31:j+1]
        self.pool_g+=q[:,4].swapaxes(1,2)@q[:,4]
        self.pool_y+=q[:,4].swapaxes(1,2)@self.ei[:,4,j-31:j+1]
        vt=self.vi.swapaxes(-1,-2)
        g=vt@self.vi;y=vt@self.ei
        g[:,4]=self.pool_g;y[:,4]=self.pool_y
        self.candidate=np.linalg.solve(g+self.eye,y)
        return np.where(accept,dest,-1)
