from pathlib import Path
import numpy as np,sys,time,ctypes as ct,importlib.util
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('exchange',BASE.parent/'131'/'run.py')
archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
prior,prev,base,align,cfg,WIDTHS,src,old=archive.prior,archive.prev,archive.base,archive.align,archive.cfg,archive.WIDTHS,archive.src,archive.old
NAMES=['Event','Base','Physical','Yoked','Foreign','Delayed','Last','Cut']
VISITS=archive.VISITS+['Pace','Reverse']
ORDER=archive.ORDER+[-5,-6]
def cut(i):return np.r_[archive.cut(i),archive.cut(i)[-1]+np.arange(1,3)*131072]
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([340000+k,n,key])
for module in (archive,prior,prev,base,base.prev,src,src.prior,src.stream123,src.stream123.source,old,align,old.express):
    module.cfg=cfg;module.rng=rng
def long(i,j):
    return ((np.arange(cfg(i)[1]//8)+rng(i,900).integers(2)+j)%2).astype(bool)
def pace(i,j):
    n=cfg(i)[1];s=n//4;L=131072;g=rng(i,910+j)
    early,swap,signs=prior.design(i)
    late=np.arange(s)%2!=np.repeat(early,2)
    slow=long(i,j)
    H=np.cumprod(1-2*(g.random((L+97,s//2))<np.where(slow,.007,.05)),axis=0)
    U=g.choice([-1.,1.],(L+1,s,2))
    Y=np.empty((L,s,4));Y[:,:,:2]=U[1:]
    for h in range(s):
        a=97-int(late[h])*(97 if slow[h//2] else 17)
        Y[:,h,2:]=U[:-1,h,::1-2*int(swap[h])]*H[a:a+L,h//2,None]*signs[h]
    Y[:,:,2:]*=2*(g.random((L,s,2))<.70)-1
    reg=(4*np.repeat(slow,2)[:,None]+2*late[:,None]+np.array([0,0,1,1])).ravel()
    return Y.reshape(L,n),rng(i,920+j).random((L,n//2)),reg
def experience(i):
    yield from archive.experience(i)
    for j in range(2):yield pace(i,j)
ptr,encode=prior.ptr,prior.encode
dll=ct.CDLL(str(BASE/'events.so'))
def bind(name,ni,np_,ret):
    f=getattr(dll,name+'132');f.argtypes=[ct.c_int]*ni+[ct.c_void_p]*np_;f.restype=ret;return f
emit=bind('emit',3,7,ct.c_int)
apply=bind('apply',2,15,None)
partial=bind('slow',2,11,ct.c_double)
class Upper(prior.Upper):
    def __init__(self,i):
        super().__init__(i)
        k,n=cfg(i);d=4*n;r=d//2-2
        def Q(key,shape):return np.linalg.qr(np.random.default_rng([340000+k,d,key]).normal(size=shape+(4,4)))[0]
        U=Q(870,(r,));self.T=np.ascontiguousarray(np.concatenate((U[:,:2],U),1).reshape(r,3,2,4))
        self.R=np.ascontiguousarray(Q(871,(r,2))[:,:,:2])
        self.buffer=np.zeros((0,d))
    def issue(self,z):
        # Replay only the partial frame on disposable state. A forecast at index
        # k can use exactly k previously closed observations. No padded learning persists.
        skip=len(self.buffer);d=self.d
        Z=np.vstack((self.buffer,z));f=np.empty((len(Z)+1,d));c=np.empty_like(f)
        l=0
        while l+512<=len(Z):
            w=Z[l:l+512];f[l:l+512],c[l:l+512]=self.step(w,w);l+=512
        self.buffer=Z[l:].copy()
        x=np.vstack((self.last,self.buffer));label=np.vstack((self.buffer,np.zeros(d)))
        M=np.zeros((2,d//2-2,2,4,8))
        scratch=(self.W.copy(),self.e.copy(),self.h.copy(),self.v.copy())
        err=partial(d,len(x),*ptr(x,label,self.T,*scratch,M,self.R,f[l:],c[l:]))
        assert 0<=err<1e-8
        return f[skip:],c[skip:]
class System:
    def __init__(self,i):
        self.a=prev.Agent(i,0);self.n=cfg(i)[1];s=self.n//4
        self.trees=[Upper(i) for _ in range(5)]
        self.acc=np.zeros((4,s,35));self.count=np.zeros(2,np.int32)
        self.memory=np.zeros((512,s),np.int32);self.last=np.zeros((s,33));self.gains=np.zeros((8,s,2))
    def step(self,obs,reg,ids,samples):
        L=len(obs);n=self.n;s=n//4;d=4*n
        flags=np.empty((L+512,s),np.int32);flags[:512]=self.memory
        grid=np.zeros((L+1,2),np.int32);lost=np.zeros((L//512,4),np.int32)
        cap=L//8+2
        packets=np.empty((4,cap,d))
        code=emit(n,L,cap,*ptr(obs,self.acc,self.count,flags,grid,packets,lost))
        assert code==0
        self.memory[:]=flags[-512:]
        a,b=grid[-1]
        ev,local=self.trees[0].issue(packets[0,:a])
        y=self.trees[1].issue(packets[1,:a])[0]
        f=self.trees[2].issue(packets[2,:a])[0]
        de=self.trees[3].issue(packets[3,:b])[0]
        z=np.zeros((L//32,d));raw=np.zeros_like(z)
        encode(n,len(z),*ptr(obs,z,raw))
        phys=self.trees[4].issue(z)[0]
        score=np.zeros((L//512,8,8,4))
        apply(n,L,*ptr(obs,grid,flags[512:],ev,phys,y,f,de,local,self.last,self.gains,reg,score,ids,samples))
        return score,flags[512:],lost,grid,packets
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def simulate(i):
    n=cfg(i)[1];t=cut(i);sys0=System(i)
    times=np.array([l+v for l,h in zip(t,t[1:]) for v in (0,31,32,(h-l)//2,h-l-1)])
    ids=np.full(t[-1],-1,np.int32);ids[times]=np.arange(len(times))
    samples=np.full((len(times),8,n,11),np.nan)
    obs=np.empty((16384,4,n));reg=np.empty((32,n),np.int32)
    score=[];regions=[];marks=[];lost=[]
    l=0
    for data,coin,g in experience(i):
        regions.append(g)
        for h in range(0,len(data),512):
            k=l%16384;u=data[h:h+512]
            r=sys0.a.step(u,coin[h:h+512],np.zeros(n))
            obs[k:k+512,0]=r[:,0];obs[k:k+512,1]=r[:,1]
            obs[k:k+512,2]=u;obs[k:k+512,3]=r[:,3]
            reg[k//512]=g
            l+=512
            if k==16384-512 or l==t[-1]:
                result=sys0.step(obs[:k+512],reg,ids[l-k-512:l],samples)
                score.append(result[0]);marks.append(result[1].astype(np.int8));lost.append(result[2])
    assert l==t[-1]
    return dict(time=times,samples=samples,score=np.concatenate(score),regions=np.array(regions),
                marks=np.concatenate(marks),lost=np.concatenate(lost),far=prev.far(i))
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
