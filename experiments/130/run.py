from pathlib import Path
import numpy as np,sys,time,ctypes as ct,importlib.util
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('duplex',BASE.parent/'129'/'run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
base,align,cfg,WIDTHS,src,old=prev.base,prev.align,prev.cfg,prev.WIDTHS,prev.src,prev.old
NAMES=['Change','Base','Last','Smooth','Private','Pool','Raw','Stale','Cut']
ORDER=[0,1,-1,2,3,-2,4,5,6,7]
VISITS=[prev.VISITS[j] if j>=0 else ['Lead','Turn'][-1-j] for j in ORDER]
def cut(i):return np.cumsum([0]+[np.diff(prev.cut(i))[j] if j>=0 else 131072 for j in ORDER])
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([320000+k,n,key])
for module in (prev,base,base.prev,src,src.prior,src.stream123,src.stream123.source,old,align,old.express):
    module.cfg=cfg;module.rng=rng
def design(i):
    n=cfg(i)[1];g=rng(i,700)
    return g.integers(2,size=n//8),g.integers(2,size=n//4),g.choice([-1.,1.],(n//4,2))
def relations(i,j):
    n=cfg(i)[1];s=n//4;L=131072;g=rng(i,710+j)
    early,swap,signs=design(i)
    late=np.arange(s)%2!=(np.repeat(early,2)^j)
    H=np.cumprod(1-2*(g.random(L+43)<.02))
    U=g.choice([-1.,1.],(L+1,s,2))
    Y=np.empty((L,s,4))
    Y[:,:,:2]=U[1:]
    for h in range(s):
        a=0 if late[h] else 43
        Y[:,h,2:]=U[:-1,h,::1-2*int(swap[h])]*H[a:a+L,None]*signs[h]*(1-2*j)
    Y[:,:,2:]*=2*(g.random((L,s,2))<.70)-1
    reg=(2*late[:,None]+np.array([0,0,1,1])).ravel()
    return Y.reshape(L,n),rng(i,730+j).random((L,n//2)),reg
def experience(i):
    x,kind,wire,signs,coin=prev.world(i);t=prev.cut(i);n=len(x[0])
    for j in ORDER:
        if j>=0:
            sl=slice(t[j],t[j+1])
            yield x[sl],coin[sl],np.repeat(prev.regions(j,n,kind,i),2)
        else:yield relations(i,-1-j)
dll=ct.CDLL(str(BASE/'change.so'))
def bind(name,count,ret=None):
    f=getattr(dll,name+'130');f.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*count if name!='slow' else [ct.c_int]+[ct.c_void_p]*count
    f.restype=ret
    return f
slow=bind('slow',11,ct.c_double);encode=bind('encode',3);compare=bind('compare',10)
def ptr(*args):
    assert all(x.flags.c_contiguous and x.dtype in [np.float64,np.int32] for x in args)
    return [x.ctypes.data for x in args]
class Upper:
    def __init__(self,i):
        k,n=cfg(i);d=4*n;r=d//2-2;self.d=d
        def Q(key,shape):return np.linalg.qr(np.random.default_rng([320000+k,d,key]).normal(size=shape+(4,4)))[0]
        U=Q(870,(r,));self.T=np.ascontiguousarray(np.concatenate((U[:,:2],U),1).reshape(r,3,2,4))
        self.R=np.ascontiguousarray(Q(871,(r,2))[:,:,:2])
        self.C=np.zeros((r,2,4,4));self.cov=self.C.copy()
        self.W=np.zeros((2*d,9));self.e=np.zeros((r+2,2));self.h=np.zeros(2*d-4);self.v=np.zeros((r,4))
        self.last=np.zeros(d)
    def step(self,x,z):
        d=self.d;r=d//2-2
        data=np.vstack((self.last,x[:-1]))
        self.last=x[-1].copy()
        M=np.zeros((2,r,2,4,8));f=np.empty_like(x);c=np.empty_like(x)
        err=slow(d,*ptr(data,z,self.T,self.W,self.e,self.h,self.v,M,self.R,f,c))
        assert 0<=err<1e-8
        self.T=align.update(self.T,self.cov,M/256,0,None)
        self.R=prev.down(self.R,self.C,M/256)
        return f,c
class System:
    def __init__(self,i):
        self.a=prev.Agent(i,0);self.u=Upper(i);self.raw=Upper(i)
        n=cfg(i)[1];self.n=n;d=n*4
        self.state=np.zeros(18*d+18*(n//4))
        self.priv=np.zeros((d,16));self.pool=np.zeros((d,d))
    def step(self,obs,reg,ids,samples):
        b=len(obs)//32;n=self.n;d=4*n
        z=np.zeros((512,d));raw=np.zeros_like(z)
        encode(n,b,*ptr(obs,z,raw))
        proposals=np.zeros((512,9,d))
        proposals[:,0],proposals[:,8]=self.u.step(z,z)
        proposals[:,6]=self.raw.step(raw,z)[0]
        score=np.zeros((b//16,9,5,4))
        compare(n,b,*ptr(obs,z,proposals,self.state,self.priv,self.pool,reg,score,ids,samples))
        return score,z,proposals,raw
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def simulate(i):
    n=cfg(i)[1];t=cut(i);sys0=System(i)
    times=np.array([l+v for l,h in zip(t,t[1:]) for v in (0,31,32,(h-l)//2,h-l-1)])
    ids=np.full(t[-1],-1,np.int32);ids[times]=np.arange(len(times))
    samples=np.full((len(times),9,n,15),np.nan)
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
    return dict(time=times,samples=samples,score=np.concatenate(score),regions=np.array(regions),picks=np.array(picks),far=prev.far(i))
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
