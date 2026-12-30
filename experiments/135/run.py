from pathlib import Path
import numpy as np,sys,time,ctypes as ct,importlib.util
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('look',BASE.parent/'133'/'run.py')
look=importlib.util.module_from_spec(spec);spec.loader.exec_module(look)
ch,prev,align,cfg,WIDTHS,ptr=look.ch,look.prev,look.align,look.cfg,look.WIDTHS,look.ptr
NAMES=['Use','Two','Stack','Round','Smooth','Direct','Wrong','Given','Mean']
VISITS=look.VISITS+['Link','Invert']
def cut(i):
    t=look.cut(i);return np.r_[t,t[-1]+1048576,t[-1]+2097152]
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([370000+k,n,key])
for module in (look,ch,prev,ch.base,ch.base.prev,ch.src,ch.src.prior,ch.src.stream123,ch.src.stream123.source,ch.old,align,ch.old.express):
    module.cfg=cfg;module.rng=rng
class Upper:
    def __init__(self,i,scale=4):
        k,n=cfg(i);d=scale*n;r=d//2-2;self.d=d
        def Q(key,shape):return np.linalg.qr(np.random.default_rng([370000+k,d,key]).normal(size=shape+(4,4)))[0]
        U=Q(870,(r,));self.T=np.ascontiguousarray(np.concatenate((U[:,:2],U),1).reshape(r,3,2,4))
        self.R=np.ascontiguousarray(Q(871,(r,2))[:,:,:2])
        self.C=np.zeros((r,2,4,4));self.cov=self.C.copy()
        self.W=np.zeros((2*d,9));self.e=np.zeros((r+2,2));self.h=np.zeros(2*d-4);self.v=np.zeros((r,4))
        self.last=np.zeros(d)
look.Upper=Upper
dll=ct.CDLL(str(BASE/'use.so'))
def bind(name,args,ret=None):
    f=getattr(dll,name+'135');f.argtypes=[ct.c_int if a=='i' else ct.c_void_p for a in args]
    f.restype=ret;return f
create=bind('create','i'+'p'*7,ct.c_void_p)
run=bind('run','pi'+'p'*11,ct.c_double)
destroy=bind('destroy','p')
def layout(i,j):
    s=cfg(i)[1]//4
    gen=rng(i,901)
    late=np.arange(s)%2!=(np.repeat(gen.integers(2,size=s//2),2)^j)
    direction=gen.choice([-1.,1.],s)*(1-2*j)
    polar=gen.choice([-1.,1.],(s,2))
    x=rng(i,910+j).random(1025)
    signs=np.cumprod(1.-2*(x<.02))
    H=np.where(late,signs[:-1,None],signs[1:,None])
    return late,direction,polar,H
def link(i,j):
    n=cfg(i)[1];s=n//4
    late,dr,polar,H=layout(i,j)
    g=rng(i,920+j);b=rng(i,930+j)
    A=g.choice([-1.,1.],(32769,s));old=g.choice([-1.,1.],(1,s,2))
    for l in range(1024):
        signs=dr*H[l]
        X=g.choice([-1.,1.],(1024,s,2));pre=np.concatenate([old,X[:-1]])
        old=X[-1:].copy()
        a=np.repeat(A[l*32+1:l*32+33],32,0)
        c=signs*np.repeat(A[l*32:l*32+32],32,0)
        mu=.45*polar*(a*pre[:,:,0]+c*pre[:,:,1])[:,:,None]
        y=2.*(g.random(mu.shape)<(mu+1)/2)-1
        changed=(H[l]!=H[l-1]) if l else np.zeros(s,bool)
        reg=(np.array([0,0,1,1])+2*late[:,None]+4*changed[:,None]).ravel().astype(np.int32)
        yield np.concatenate([X,y],2).reshape(1024,n),b.random((1024,n//2)),reg,signs
def experience(i):
    n=cfg(i)[1];zero=np.zeros(n//4)
    for data,coin,g,side,w in look.experience(i):
        reg=np.array(g,np.int32)
        for l in range(0,len(data),1024):
            yield data[l:l+1024],coin[l:l+1024],reg,zero
    for j in [0,1]:yield from link(i,j)
class System:
    def __init__(self,i):
        self.a=look.System(i,0);self.u=Upper(i,16);self.peers=[Upper(i,16) for _ in range(4)]
        n=cfg(i)[1];self.n=n;self.offset=0;self.handle=None
        self.buf=np.empty((1024,12,n));self.mid=np.empty((32,2,4*n))
        self.state=np.zeros(4*16*n+4*n)
        self.cv=np.zeros((9,n+n//4,2));self.zero=np.zeros((512,n))
    def close(self):
        self.a.close()
        if self.handle is not None:
            destroy(self.handle);self.handle=None
            for p in self.peers:look.end(p.handle)
    def step(self,x,coins,g,truth,ids,samples,debug=None):
        u=self.u;n=self.n;assert x.shape==(1024,n) and coins.shape==(1024,n//2) and g.shape==(n,) and truth.shape==(n//4,)
        if self.offset==0:
            u.M=np.zeros((2,len(u.R),2,4,8))
            self.handle=create(n,*ptr(u.T,u.W,u.e,u.h,u.v,u.M,u.R))
            for p in self.peers:
                p.M=np.zeros_like(u.M)
                p.handle=look.begin(p.d,*ptr(p.T,p.W,p.e,p.h,p.v,p.M,p.R))
            self.table=(ct.c_void_p*4)(*[p.handle for p in self.peers])
        for l in [0,512]:
            k=slice(l,l+512)
            self.buf[k]=self.a.step(x[k],coins[k],self.zero,self.mid[l//32:l//32+16])
        score=np.zeros((9,9,7))
        err=run(self.handle,self.offset,*ptr(self.state,self.cv,self.buf,self.mid,truth,g,score,ids,samples,debug),ct.addressof(self.table))
        assert 0<=err<1e-8
        self.offset=(self.offset+1)%512
        if self.offset==0:
            destroy(self.handle);self.handle=None
            for p in self.peers:
                look.end(p.handle)
                p.T=align.update(p.T,p.cov,p.M/256,0,None)
                p.R=prev.down(p.R,p.C,p.M/256)
            u.T=align.update(u.T,u.cov,u.M/256,0,None)
            u.R=prev.down(u.R,u.C,u.M/256)
        return score
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def simulate(i):
    sys0=System(i);t=cut(i);n=sys0.n
    times=np.array([l+v for l,h in zip(t,t[1:]) for v in (0,31,32,1023,1024,h-l-1)])
    samples=np.full((len(times),9,n,12),np.nan)
    ids=np.full(t[-1],-1,np.int32);ids[times]=np.arange(len(times))
    regions=[];score=[];picks=[]
    for k,(x,c,g,truth) in enumerate(experience(i)):
        s=sys0.step(x,c,g,truth,ids[k*1024:k*1024+1024],samples)
        np.testing.assert_allclose(s[1,:,0].sum(),np.square(sys0.buf[:,2]-sys0.buf[:,4]).sum(),rtol=1e-10,atol=1e-10)
        regions.append(g);score.append(s)
        picks.append(sys0.buf[:,3,::2].sum(0).astype(np.uint16))
    sys0.close();assert len(score)==t[-1]//1024
    return dict(time=times,samples=samples,regions=np.array(regions),score=np.array(score),picks=np.array(picks),
                H=np.array([layout(i,j)[-1] for j in (0,1)]),far=prev.far(i))
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
