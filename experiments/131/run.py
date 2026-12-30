from pathlib import Path
import numpy as np,sys,time,ctypes as ct,importlib.util
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('change',BASE.parent/'130'/'run.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
prev,base,align,cfg,WIDTHS,src,old=prior.prev,prior.base,prior.align,prior.cfg,prior.WIDTHS,prior.src,prior.old
NAMES=['Exchange','Base','Physical','Random','Blind','Given','Global','Cut']
ORDER=prior.ORDER[:6]+[-3,-4]+prior.ORDER[6:]
VISITS=prior.VISITS[:6]+['Split','Regroup']+prior.VISITS[6:]
def cut(i):return np.cumsum([0]+[np.diff(prev.cut(i))[j] if j>=0 else 131072 for j in ORDER])
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([330000+k,n,key])
for module in (prior,prev,base,base.prev,src,src.prior,src.stream123,src.stream123.source,old,align,old.express):
    module.cfg=cfg;module.rng=rng
def layout(i,j):return rng(i,740+j).permutation(cfg(i)[1]//4)
def split(i,j):
    n=cfg(i)[1];s=n//4;L=131072;g=rng(i,750+j)
    _,swap,signs=prior.design(i)
    slots=np.argsort(layout(i,j));late=slots%2
    H=np.cumprod(1-2*(g.random((L+43,s//4))<.02),axis=0)
    U=g.choice([-1.,1.],(L+1,s,2))
    Y=np.empty((L,s,4))
    Y[:,:,:2]=U[1:]
    for h in range(s):
        a=0 if late[h] else 43
        Y[:,h,2:]=-U[:-1,h,::1-2*int(swap[h])]*H[a:a+L,slots[h]//4,None]*signs[h]
    Y[:,:,2:]*=2*(g.random((L,s,2))<.70)-1
    reg=(2*late[:,None]+np.array([0,0,1,1])).ravel()
    return Y.reshape(L,n),rng(i,760+j).random((L,n//2)),reg
def experience(i):
    for j,record in enumerate(prior.experience(i)):
        if j==6:
            for v in range(2):yield split(i,v)
        yield record
ptr,encode=prior.ptr,prior.encode
apply=ct.CDLL(str(BASE/'exchange.so')).apply131
apply.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*8;apply.restype=None
class Station(prior.Upper):
    def __init__(self,i,order):
        super().__init__(i)
        k,n=cfg(i);d=4*n;r=d//2-2
        def Q(key,shape):return np.linalg.qr(np.random.default_rng([330000+k,d,key]).normal(size=shape+(4,4)))[0]
        U=Q(870,(r,));self.T=np.ascontiguousarray(np.concatenate((U[:,:2],U),1).reshape(r,3,2,4))
        self.R=np.ascontiguousarray(Q(871,(r,2))[:,:,:2])
        self.order=order.copy()
    def move(self,order):
        s=len(order);q=np.argsort(self.order)[order]
        if np.array_equal(order,self.order):return
        pick=np.concatenate([(o+np.arange(s*w).reshape(s,w)[q]).ravel() for o,w in [(0,4),(4*s,2),(6*s,1)]])
        for a in [self.T,self.cov,self.R,self.C,self.e,self.v]:
            a[:len(pick)]=a[pick]
        idx=(pick[:,None]*4+np.arange(4)).ravel()
        for a in [self.W,self.h]:a[:len(idx)]=a[idx]
        self.last=self.last.reshape(s,16)[q].ravel()
        self.order=order.copy()
    def predict(self,z):
        perm=(16*self.order[:,None]+np.arange(16)).ravel()
        u=np.ascontiguousarray(z[:,perm])
        p,c=self.step(u,u)
        return p[:,np.argsort(perm)],c[:,np.argsort(perm)]
class Global:
    def __init__(self,d):
        self.tail=np.zeros((2,d));self.L=np.zeros((2*d,2));self.R=np.zeros((2,d))
    def predict(self,z):
        a=np.vstack((self.tail,z));X=np.hstack((a[1:-1],a[:-2]))
        out=(X@self.L)@self.R
        self.tail=z[-2:].copy()
        M=z.T@X/512
        self.L=np.linalg.svd(M,full_matrices=False)[2][:2].T
        W=X@self.L
        self.R=np.linalg.solve(W.T@W/512+np.eye(2)*1e-6,W.T@z/512)
        return out
def proposals(z,order,quartets):
    X=z.reshape(512,-1,16).transpose(1,0,2)[order[quartets]]
    # Four sites, six edges and two orientations of each edge.
    left=np.array([0,2,0,1,0,2]);right=np.array([1,3,2,3,3,1])
    u=X[:,np.r_[left,right]];v=X[:,np.r_[right,left]]
    score=np.zeros(u.shape[:2])
    for lag in (1,2):
        A=[u[:,:,a+lag:a+256].swapaxes(-1,-2)@v[:,:,a:a+256-lag]/(256-lag) for a in (0,256)]
        score+=(A[0]*A[1]).sum((-1,-2))
    return (score[:,:6]+score[:,6:]).reshape(-1,3,2).sum(2)
def exchange(order,quartets,choices):
    new=order.copy()
    j=quartets[:,1];k=quartets[np.arange(len(choices)),1+choices]
    new[j]=order[k];new[k]=order[j]
    return new
class System:
    def __init__(self,i):
        self.a=prev.Agent(i,0);self.n=cfg(i)[1];s=self.n//4
        self.i=i;self.t=cut(i)
        self.state=np.zeros(16*s)
        self.trees={m:Station(i,rng(i,801).permutation(s) if m==3 else np.arange(s)) for m in (0,2,3,4,5)}
        self.pool=Global(self.n*4);self.match=rng(i,800);self.blind=rng(i,802)
        self.orders=[];self.choices=[];self.quads=[]
    def step(self,obs,reg,ids,samples):
        b=len(obs)//32;n=self.n;d=4*n;s=n//4
        z=np.zeros((512,d));raw=np.zeros_like(z)
        encode(n,b,*ptr(obs,z,raw))
        proposals0=np.zeros((512,8,d))
        l=len(self.orders)*16384
        j=np.searchsorted(self.t[1:],l,side='right')
        self.trees[5].move(layout(self.i,j-6) if j in (6,7) else np.arange(s))
        self.orders.append(np.stack([tree.order for tree in self.trees.values()]))
        for m,tree in self.trees.items():
            proposals0[:,m],local=tree.predict(z)
            if m==2:proposals0[:,7]=local
        proposals0[:,6]=self.pool.predict(z)
        score=np.zeros((b//16,8,5,4))
        apply(n,b,*ptr(obs,z,proposals0,self.state,reg,score,ids,samples))
        if b==512:
            quad=(self.match.permutation(s//2)[:,None]*2+np.arange(2)).reshape(-1,4)
            a=self.trees[0];blind=self.trees[4]
            cost=proposals(z,a.order,quad)
            choices=cost.argmax(1)
            self.choices.append(cost);self.quads.append(quad)
            a.move(exchange(a.order,quad,choices))
            blind.move(exchange(blind.order,quad,(choices>0)*self.blind.integers(1,3,len(choices))))
        return score,z,proposals0,raw
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def simulate(i):
    n=cfg(i)[1];t=cut(i);sys0=System(i)
    times=np.array([l+v for l,h in zip(t,t[1:]) for v in (0,31,32,(h-l)//2,h-l-1)])
    ids=np.full(t[-1],-1,np.int32);ids[times]=np.arange(len(times))
    samples=np.full((len(times),8,n,15),np.nan)
    obs=np.empty((16384,4,n));reg=np.empty((32,n),np.int32)
    score=[];regions=[];picks=[]
    l=0
    for data,coin,g in experience(i):
        regions.append(g)
        for h in range(0,len(data),512):
            k=l%16384;u=data[h:h+512]
            r=sys0.a.step(u,coin[h:h+512],np.zeros(n))
            obs[k:k+512,0]=r[:,0];obs[k:k+512,1]=r[:,1]
            obs[k:k+512,2]=u;obs[k:k+512,3]=r[:,3]
            reg[k//512]=g
            picks.append(r[:,3,::2].sum(0).astype(np.uint16))
            l+=512
            if k==16384-512 or l==t[-1]:
                score.append(sys0.step(obs[:k+512],reg,ids[l-k-512:l],samples)[0])
    assert l==t[-1]
    return dict(orders=np.array(sys0.orders),cost=np.array(sys0.choices),quad=np.array(sys0.quads),groups=np.stack([np.argsort(layout(i,j))//4 for j in range(2)]),time=times,samples=samples,score=np.concatenate(score),regions=np.array(regions),picks=np.array(picks),far=prev.far(i))
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
