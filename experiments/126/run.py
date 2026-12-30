from stream126 import *
import time,ctypes as ct
B=32
NAMES=['Roam','Private','Stay','Copy','Pool','Shuffle','Floor','Bottom','Zero','Previous','Pair','Full']
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
lib=ct.CDLL(str(BASE/'roam.so')).roam126
lib.argtypes=[ct.c_int]+[ct.c_void_p]*15+[ct.c_int]+[ct.c_void_p]*8
lib.restype=ct.c_double
class Reader(old.Cascade):
    def __init__(self,i,m,order,shuffle):
        super().__init__(i)
        self.m=m;self.order=order;self.shuffle=shuffle;self.start=0
        self.spare=np.zeros_like(self.W[:-4]);self.hold=self.spare.copy()
    def step(self,data,ticks,debug=False):
        n=data.shape[1];r=n//2-2;s=r+1;b=self.start;self.start+=16
        p=np.empty((5,512,n));M=np.zeros((2,r,2,4,8))
        prod=np.zeros((16,r+2,2));g=np.empty((16,r+2));tail=np.zeros((r+2,2))
        idx=np.full(512,-1,np.int32)
        trace=np.empty((512,4,2*n-4))
        args=[data,self.T,self.W,self.cv,self.last,self.prev,M,p,prod,tail,g,None,None,idx,trace]
        self.trial=np.zeros((16,s,2));self.accept=np.zeros((16,s))
        self.alt=np.zeros((16,s));self.log=np.empty((16,2,s,4,9)) if self.capture else None
        other=[self.order[b:b+16],self.shuffle[b:b+16],self.accept,self.trial,self.spare,self.hold,self.alt,self.log]
        assert data.shape==(513,n) and len(other[0])==16 and not len(ticks)
        assert all(a is None or (a.flags.c_contiguous and a.dtype==(np.int32 if any(a is z for z in (idx,*other[:2])) else np.float64)) for a in args+other)
        def ptr(a):return None if a is None else a.ctypes.data
        err=lib(n,*map(ptr,args),self.m,*map(ptr,other))
        assert 0<=err<1e-9
        self.g=g[:,:s]
        self.T=align.update(self.T,self.cov,M/256,0,None)
        return p,prod,tail,g,None,None,err,trace,M
    capture=False
class Network(prior.Modes):
    def __init__(self,i,m,order,sh):
        super().__init__(i);self.base=Reader(i,m,order,sh)
    def observe(self,x,ticks):
        n=x.shape[1]
        y,pk,terms,_,(_,tr,_)=self.step(x,np.arange(512),True)
        add=tr[:,0].reshape(512,-1,4)*self.base.g.repeat(32,axis=0)[:,:,None]
        add+=terms
        return pk[0],add[ticks],add[:,:n//4].reshape(512,n)

def simulate(i):
    x,kind=world(i);n=cfg(i)[1];t=cut(i);nb=t[-1]//32;ns=n//2-1
    order,sh=schedule(i)
    ticks=np.array([t0+v for t0,t1 in zip(t,t[1:]) for v in (0,31,32,(t1-t0)//2,t1-t0-2)])
    K=len(ticks);loss=np.zeros((12,nb));axes=np.zeros((12,nb,2));samples=np.empty((12,K,n))
    terms=np.empty((K,ns,4));mat=np.empty((K,ns-1,2,2,4))
    alternate=np.zeros((nb,ns));strength=np.zeros((7,nb,ns),np.uint8);trial=np.zeros((nb,ns,2))
    raw=np.zeros((12,4,64,n))
    targets={j:frames(i,j)[1] for j in (1,3,5)}
    def record(m,y,data,sl,j,ids,idx,end):
        samples[m,ids]=y[idx]
        diff=y-data[1:]
        if end:diff[-1]=0
        err=(diff**2).reshape(16,32,n).sum(1)
        loss[m,sl]=err.sum(1)
        if j in targets:axes[m,sl]=((diff@targets[j].T)**2).reshape(16,B,2).sum(1)
        else:raw[m,j//2,sl.start-t[j]//32:sl.stop-t[j]//32]=err
    for m in range(7):
        c=Network(i,m,order,sh)
        for l in range(0,len(x)-1,512):
            h=l+512;sl=slice(l//B,h//B);j=np.searchsorted(t[1:],l,side='right')
            ids=np.flatnonzero((ticks>=l)&(ticks<h));idx=ticks[ids]-l
            if not m:mat[ids]=c.base.T[:,:2]
            data=x[l:h+1];y,v,bottom=c.observe(data,idx)
            strength[m,sl]=c.base.accept
            record(m,y,data,sl,j,ids,idx,h==t[j+1])
            if not m:
                terms[ids]=v;alternate[sl]=c.base.alt;trial[sl]=c.base.trial
                for w,a in enumerate([bottom,np.zeros_like(y),data[:-1]],7):
                    record(w,a,data,sl,j,ids,idx,h==t[j+1])
    for m in (10,11):
        y=align.old.flat(x,m==10)
        for l in range(0,len(x)-1,512):
            h=l+512;sl=slice(l//B,h//B);j=np.searchsorted(t[1:],l,side='right')
            ids=np.flatnonzero((ticks>=l)&(ticks<h))
            record(m,y[l:h],x[l:h+1],sl,j,ids,ticks[ids]-l,h==t[j+1])
    return dict(time=ticks,input=x[ticks],target=x[ticks+1],examples=samples,sampleT=mat,
                terms=terms,loss=loss,axes=axes,raw=raw,kind=kind,order=order,shuffle=sh,
                alternate=alternate,strength=strength,trial=trial)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
