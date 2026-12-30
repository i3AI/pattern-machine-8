"""Read one motor memory or fit its contribution to a shared sensory prediction."""
import numpy as np
from pm8.recruit import practice,command,Store,rows,project,K

NAMES=['Compose','Convex','Whole','Recent','Pool','First','Known','Idle']
PROBES=['Compose','Convex','Whole','Direct','Parts','Known','Idle']
M=len(NAMES);L=len(PROBES)

def simplex(a):
    positive=np.maximum(0,a)
    sorted_a=np.sort(a,axis=-1)[...,::-1]
    levels=(np.cumsum(sorted_a,axis=-1)-1)/np.arange(1,K+1)
    return np.maximum(0,a-np.maximum(0,levels.max(-1,keepdims=True)))

def combine(first,bank,v,e):
    # n by method by slot by input by output. Padding is filled with F.
    delta=bank-first[:,:,None]
    forecasts=v[:,:,None]@delta
    target=e-v@first
    f=forecasts.reshape(*bank.shape[:3],-1)
    gram=f@f.swapaxes(-1,-2)
    rhs=f@target.reshape(*target.shape[:2],-1,1)
    coef=np.linalg.solve(gram+np.eye(K),rhs)[...,0]
    weights=coef.clip(-1,1)
    weights[:,1]=simplex(coef[:,1])
    return first+(weights[...,None,None]*delta).sum(2),weights

def posterior(prob,loss,var,valid):
    score=np.where(valid,np.log(prob.clip(1e-30))-loss/(2*var),-np.inf)
    mass=np.exp(score-score.max(-1,keepdims=True))
    return .9*mass/mass.sum(-1,keepdims=True)+.1*valid/valid.sum(-1,keepdims=True)

class Library(Store):
    def __init__(self,initial,var,v,e):
        super().__init__(initial,var,v,e)
        self.first=initial
        self.w[:]=initial[:,None,None]
        self.hv=np.zeros((self.n,2,8,initial.shape[1]))
        self.he=np.zeros_like(self.hv)

    def choose(self,known):
        standard=self.select(known,self.first)
        standard[:,:2],coeff=combine(self.first[:,None],self.w[:,:2],self.hv,self.he)
        return standard,coeff
    def update(self,v,e):
        self.hv[:,:,self.tick%8]=v[:,:2]
        self.he[:,:,self.tick%8]=e[:,:2]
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
        accept&=self.tick>=64
        cap=np.array([K,K,K])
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

class Test:
    """Fresh inference for each branch. The live library receives no evidence."""
    def __init__(self,first,bank,prob,v,e,parts,var):
        self.first=np.stack([first,first,parts[:,0]],axis=1)
        self.bank=np.repeat(bank[:,None],3,axis=1)
        self.bank[:,2]=parts[:,:1]
        self.bank[:,2,:3]=parts[:,1:4]
        self.prob=prob.copy()
        self.var=var[:,None]
        self.v=np.repeat(v[:,None],L,axis=1)
        self.e=np.repeat(e[:,None],L,axis=1)
        self.i=np.arange(len(first))
    def choose(self,known):
        ids=[0,1,4]
        combo,weights=combine(self.first,self.bank,self.v[:,ids],self.e[:,ids])
        first=self.first[:,0]
        v=self.v[:,3];vt=v.swapaxes(-1,-2)
        direct=first+np.linalg.solve(vt@v+np.eye(v.shape[-1]),vt@(self.e[:,3]-v@first))
        single=self.bank[self.i,0,self.prob.argmax(1)]
        return np.stack([combo[:,0],combo[:,1],single,direct,combo[:,2],known,np.zeros_like(first)],axis=1),weights
    def update(self,t,v,e):
        loss=((e[:,2,None]-rows(v[:,2,None],self.bank[:,0]))**2).sum(-1)
        self.prob=posterior(self.prob,loss,self.var,self.prob>0)
        self.v[:,:,t%8]=v
        self.e[:,:,t%8]=e
