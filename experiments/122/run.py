from world import *
import ctypes as ct,time
B=32
NAMES=['Cascade','Bottom','Bridge','Split','Pair','Full','Zero','NoTop','Unscaled']
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def layers(n):
    r=n//2-2
    return [*groups(n),slice(r,r+1)]
lib=ct.CDLL(str(BASE/'cascade.so')).cascade122
lib.argtypes=[ct.c_int]+[ct.c_void_p]*15;lib.restype=ct.c_double

class Cascade:
    def __init__(self,i):
        n=cfg(i)[1];r=n//2-2
        self.T=align.start(i);self.cov=np.zeros((r,2,4,4))
        self.W=np.zeros((2*n,9));self.cv=np.zeros((r+2,2))
        self.last=np.zeros(2*n-4);self.prev=np.zeros((r,4))
    def step(self,data,ticks,debug=False):
        n=data.shape[1];r=n//2-2;count=len(ticks)
        p=np.empty((5,512,n));M=np.zeros((2,r,2,4,8))
        prod=np.zeros((16,r+2,2));g=np.empty((16,r+2));tail=np.zeros((r+2,2))
        w=np.empty((count,2*n,9));record=np.zeros((count,4,2*n))
        idx=np.full(512,-1,np.int32);idx[ticks]=np.arange(count)
        trace=np.empty((512,4,2*n-4)) if debug else None
        args=[data,self.T,self.W,self.cv,self.last,self.prev,M,p,prod,tail,g,w,record,idx,trace]
        assert data.shape==(513,n)
        assert all(a is None or (a.flags.c_contiguous and a.dtype==(np.int32 if a is idx else np.float64)) for a in args)
        err=lib(n,*(a.ctypes.data if a is not None else None for a in args))
        assert 0<=err<1e-9
        # The 120 frame helper keeps an unused complement of the target basis.
        self.T=align.update(self.T,self.cov,M/256,0,None)
        return p,prod,tail,g,w,record,err,trace,M

class Split:
    """Exactly the Local readout in 121. Other readouts are discarded."""
    def __init__(self,i):
        n=cfg(i)[1];r=n//2-2
        self.T=align.start(i);self.cov=np.zeros((r,2,4,4))
        self.W=np.zeros((n,9));self.C=np.zeros(r+1);self.V=np.zeros(r+1)
        self.last=np.zeros(2*n-4);self.prev=np.zeros((r,4))
        self.order=np.arange(n,dtype=np.int32);self.sh=rng(i,81)
    def step(self,data):
        n=data.shape[1];initial=self.last.copy();p=np.empty((512,n));q=np.empty_like(p)
        log,M,*_=align.epoch(data,self.order,self.T,self.W,self.last,self.prev,p,q)
        perm=np.stack([self.sh.permutation(n//2-1) for _ in range(16)]).astype(np.int32)
        y,prod,gains,charges,tail=express.express(data,self.T,log,initial,perm,self.C,self.V)
        np.testing.assert_array_equal(y[4],p)
        self.T=align.update(self.T,self.cov,M,0,None)
        return y[0]

def simulate(i):
    x=world(i);n=cfg(i)[1];t=cut(i);nb=t[-1]//32
    c=Cascade(i);s=Split(i)
    ticks=np.array([t0+v for t0,t1 in zip(t,t[1:]) for v in (0,31,32,(t1-t0)//2,t1-t0-2)])
    K=len(ticks);loss=np.zeros((9,nb));axes=np.zeros((9,nb,4));samples=np.empty((9,K,n))
    gains=np.empty((nb,n//2));prods=np.empty((nb,n//2,2));tails=np.empty((len(VISITS),n//2,2))
    mat=np.empty((K,n//2-2,2,2,4));weights=np.empty((K,2*n,9));logs=np.empty((K,4,2*n))
    targets={j:frames(i,j)[1] for j in CONTROL}
    worst=0.
    for l in range(0,len(x)-1,512):
        h=l+512;sl=slice(l//B,h//B);j=np.searchsorted(t[1:],l,side='right')
        ids=np.flatnonzero((ticks>=l)&(ticks<h));idx=ticks[ids]-l
        mat[ids]=c.T[:,:2];data=x[l:h+1]
        p,prods[sl],tail,gains[sl],weights[ids],logs[ids],err,_,_=c.step(data,idx)
        worst=max(worst,err)
        if h==t[j+1]:tails[j]=tail
        for m,y in zip([0,1,2,7,8,3,6],[*p,s.step(data),np.zeros_like(p[0])]):
            samples[m,ids]=y[idx]
            diff=y-data[1:]
            if h==t[j+1]:diff[-1]=0
            loss[m,sl]=(diff**2).reshape(16,-1).sum(1)
            if j in targets:
                Q=targets[j]
                axes[m,sl,:len(Q)]=((diff@Q.T)**2).reshape(16,B,-1).sum(1)
    for m in (4,5):
        p=align.old.flat(x,m==4);samples[m]=p[ticks];p-=x[1:];p[t[1:]-1]=0
        loss[m]=(p**2).reshape(nb,-1).sum(1)
        for j,Q in targets.items():
            d=p[t[j]:t[j+1]]@Q.T
            axes[m,t[j]//B:t[j+1]//B,:len(Q)]=(d**2).reshape(-1,B,len(Q)).sum(1)
        del p
    out=dict(time=ticks,input=x[ticks],target=x[ticks+1],examples=samples,sampleT=mat,
             sampleW=weights,signals=logs,products=prods,crossing=tails,gains=gains,
             loss=loss,axes=axes,identity=np.array(worst))
    contributions(out,i)
    return out

def contributions(a,i):
    t=cut(i);n=cfg(i)[1];prod=a['products'].copy()
    prod[t[1:]//32-1]-=a['crossing']
    g=a['gains'];z=2*g*prod[:,:,0]-g*g*prod[:,:,1];L=a['loss']
    out=np.stack([z[:,sl].sum(1) for sl in layers(n)],1)
    for actual,expected in [(out.sum(1),L[6]-L[0]),(out[:,0],L[6]-L[1]),
                            (out[:,-1],L[7]-L[0]),(z[:,-1],L[1]-L[2])]:
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-8)
    return out
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
