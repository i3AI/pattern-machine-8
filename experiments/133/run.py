from pathlib import Path
import numpy as np,sys,time,ctypes as ct,importlib.util
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('change',BASE.parent/'130'/'run.py')
ch=importlib.util.module_from_spec(spec);spec.loader.exec_module(ch)
prev,align,cfg,WIDTHS=ch.prev,ch.align,ch.cfg,ch.WIDTHS
NAMES=['Live','Fast','Recent','Swap','Random','Legacy','Given']
ORDER=[0,-1,1,2,-2,3,4,-3,5,6,7]
VISITS=[prev.VISITS[j] if j>=0 else ['Lead','Common','Many'][-1-j] for j in ORDER]
def cut(i):return np.cumsum([0]+[np.diff(prev.cut(i))[j] if j>=0 else 131072 for j in ORDER])
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([350000+k,n,key])
for module in (ch,prev,ch.base,ch.base.prev,ch.src,ch.src.prior,ch.src.stream123,ch.src.stream123.source,ch.old,align,ch.old.express):
    module.cfg=cfg;module.rng=rng
def attention(i,many):
    n=cfg(i)[1];s=n//4;L=131072;g=rng(i,800+many)
    early,swap,signs=ch.design(i)
    late=np.arange(s)%2!=(np.repeat(early,2)^many)
    H=np.cumprod(1-2*(g.random((L+43,s//4 if many else 1,2))<.01),axis=0)
    U=g.choice([-1.,1.],(L+1,s,2))
    Y=np.empty((L,s,4));Y[:,:,:2]=U[1:]
    side=np.zeros((L,s),np.int8)
    for h in range(s):
        a=0 if late[h] else 43
        one,two=H[a:a+L,h//4 if many else 0].T
        b=side[:,h]=(one!=two)^swap[h]
        Y[:,h,2:]=(U[np.arange(L),h,b]*one)[:,None]*signs[h]*(1-2*many)
    Y[:,:,2:]*=2*(g.random((L,s,2))<.70)-1
    reg=(2*late[:,None]+np.array([0,0,1,1])).ravel()
    return Y.reshape(L,n),rng(i,820+many).random((L,n//2)),reg,side
def experience(i):
    x,kind,wire,signs,coin=prev.world(i);t=prev.cut(i);n=len(x[0])
    for j in ORDER:
        if j>=0:
            sl=slice(t[j],t[j+1])
            yield x[sl],coin[sl],np.repeat(prev.regions(j,n,kind,i),2),None,wire[j]
        elif j==-1:yield *ch.relations(i,0),None,np.zeros(n)
        else:yield *attention(i,-2-j),None
def evaluate(side,L,n,w):
    if side is None:return np.full((L,n//4),-1,np.int8),np.broadcast_to(w,(L,n))
    out=side.copy();out[0]=-1
    change=side[1:]!=side[:-1]
    for l in range(1,9):
        a=out[l:];a[change[:len(a)]]|=2
    wire=np.zeros((L,n));wire[:,1::4]=np.vstack((side[1:],side[-1:]))
    wire[:,::4]=1-wire[:,1::4]
    return out,wire
dll=ct.CDLL(str(BASE/'look.so'))
def bind(name,args,ret=None):
    f=getattr(dll,name+'133');f.argtypes=[ct.c_int if a=='i' else ct.c_void_p for a in args]
    f.restype=ret
    return f
begin=bind('begin','i'+'p'*7,ct.c_void_p);end=bind('end','p')
live=bind('live','piii'+'p'*15,ct.c_double);measure=bind('score','ippppp')
def ptr(*args):
    assert all(x is None or x.flags.c_contiguous and x.dtype in [np.float64,np.int8,np.int32] for x in args)
    return [x.ctypes.data if x is not None else None for x in args]
class Upper:
    def __init__(self,i):
        k,n=cfg(i);d=4*n;r=d//2-2;self.d=d
        def Q(key,shape):return np.linalg.qr(np.random.default_rng([350000+k,d,key]).normal(size=shape+(4,4)))[0]
        U=Q(870,(r,));self.T=np.ascontiguousarray(np.concatenate((U[:,:2],U),1).reshape(r,3,2,4))
        self.R=np.ascontiguousarray(Q(871,(r,2))[:,:,:2])
        self.C=np.zeros((r,2,4,4));self.cov=self.C.copy()
        self.W=np.zeros((2*d,9));self.e=np.zeros((r+2,2));self.h=np.zeros(2*d-4);self.v=np.zeros((r,4))
        self.last=np.zeros(d)
class System:
    def __init__(self,i,mode):
        self.a=prev.Agent(i,0);self.u=Upper(i);self.mode=mode;self.n=n=cfg(i)[1]
        self.cv=np.zeros((n//2,2));self.state=np.r_[np.zeros(4*n),np.ones(n)]
        self.offset=0;self.handle=None;self.buf=np.empty((512,12,n))
        self.prior=np.zeros(n)
    def close(self):
        if self.handle is not None:end(self.handle);self.handle=None
    def step(self,data,coin,wire,trace=None):
        a,u,n=self.a,self.u,self.n;tr=a.tree
        if self.offset==0:
            u.M=np.zeros((2,len(u.R),2,4,8))
            self.handle=begin(u.d,*ptr(u.T,u.W,u.e,u.h,u.v,u.M,u.R))
        M=np.zeros((2,len(a.R),2,4,8))
        assert data.shape==(512,n) and coin.shape==(512,n//2) and wire.shape==data.shape
        err=live(self.handle,self.offset,self.mode,n,*ptr(data,coin,tr.T,tr.W,tr.cv,tr.last,tr.prev,M,a.R,
                     self.state,u.last,self.cv,wire,self.buf,trace))
        assert 0<=err<1e-8
        self.offset=(self.offset+16)%512
        if self.offset==0:
            self.close()
            u.T=align.update(u.T,u.cov,u.M/256,0,None)
            u.R=prev.down(u.R,u.C,u.M/256)
        tr.T=align.update(tr.T,tr.cov,M/256,0,None)
        a.R=prev.down(a.R,a.C,M/256)
        return self.buf
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def simulate(i):
    n=cfg(i)[1];t=cut(i);systems=[System(i,m) for m in range(7)]
    times=np.array([l+v for l,h in zip(t,t[1:]) for v in (0,31,32,(h-l)//2,h-l-2,h-l-1)])
    samples=np.zeros((len(times),7,12,n))
    score=np.zeros((t[-1]//512,7,9,8))
    picks=np.empty((len(score),7,n//2),np.uint16)
    regions=[];sides=[];coins=[];wires=[];roles=[];ix=0
    for j,(x,coin,reg,side,w) in enumerate(experience(i)):
        g=np.array(reg,np.int32);regions.append(g);a,wire=evaluate(side,len(x),n,w)
        if side is not None:sides.append(side)
        for l in range(0,len(x),512):
            k=l+t[j];sl=slice(l,l+512);b=np.ascontiguousarray(wire[sl])
            ids=np.flatnonzero((times>=k)&(times<k+512));q=times[ids]-k
            if len(ids):coins.append(coin[sl][q]);wires.append(b[q])
            for m,sys0 in enumerate(systems):
                r=sys0.step(x[sl],coin[sl],b)
                measure(n,*ptr(r,g,a[sl],score[ix,m],sys0.prior))
                picks[ix,m]=r[:,3,::2].sum(0)
                if len(ids):samples[ids,m]=r[q]
            ix+=1
    for s in systems:s.close()
    assert ix==len(score)
    return dict(time=times,samples=samples,score=score[:,:,:,:6],regions=np.array(regions),
                picks=picks,far=prev.far(i),side=np.array(sides),coins=np.vstack(coins),wires=np.vstack(wires))
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
