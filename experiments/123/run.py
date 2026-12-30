from stream123 import *
import ctypes as ct,time
B=32
NAMES=['Mode','Base','Fast','Mean','Pair','Full','Zero','Top','Fixed']
MODELS=[0,2,3,7,8]
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
lib=ct.CDLL(str(BASE/'modes.so')).modes123
lib.argtypes=[ct.c_int]+[ct.c_void_p]*13;lib.restype=None

def normalize(v):
    w=np.linalg.norm(v,axis=-1,keepdims=True)
    return v/np.where(w==0,1,w)

def project(T,a,k):
    out=[a.reshape(2,-1,4)]
    for sl in groups(a.shape[1]):
        out.append(np.einsum('rsi,sji->rsj',out[-1],T[sl,k]).reshape(2,-1,4))
    return np.concatenate(out,axis=1)
def effect(T,U,gain,p,q):
    a=project(T,p,0);b=project(T,q,1)
    D=(b[:,:,:,None]*a[:,:,None,:]).reshape(2,len(U[0]),16)
    z=np.einsum('msi,rsi->rms',U,D)
    v=z[0]*z[1];v[1]=(D[0]*D[1]).sum(1)
    v*=gain
    m=v.sum(1)
    return np.r_[m[:3],v[0,-1],m[3]]
class Modes:
    def __init__(self,i):
        n=cfg(i)[1];s=n//2-1
        self.base=old.Cascade(i)
        self.U=np.zeros((4,s,16))
        self.U[3]=normalize(rng(i,170).normal(size=(s,16)))
        self.last=np.zeros((s,16));self.mean=self.last.copy()
        self.cv=np.zeros((4,s,2));self.C=np.zeros((s,16,16))
    def gain(self):
        v=self.cv[...,1];return np.clip(self.cv[...,0]/np.where(v==0,1,v),0,1)
    def step(self,x,ticks,debug=False):
        n=x.shape[1];s=n//2-1;T=self.base.T
        p,_,_,_,_,_,_,trace,_=self.base.step(x,[],True)
        pk=np.empty((5,512,n));G=np.zeros((17,s,16));G[0]=self.last
        mean=np.zeros_like(self.mean);a=np.zeros_like(self.cv);gain=self.gain()
        idx=np.full(512,-1,np.int32);idx[ticks]=np.arange(len(ticks))
        cs=np.empty((len(ticks),s,4));isolated=np.zeros((17,s))
        args=[T,x,p[0],trace,self.U,gain,G,mean,a,pk,idx,cs,isolated]
        assert all(k.flags.c_contiguous and k.dtype==(np.int32 if k is idx else np.float64) for k in args)
        lib(n,*(k.ctypes.data for k in args))
        self.last=G[-1].copy()
        self.mean=.75*self.mean+.25*mean
        self.U[2]=normalize(self.mean)
        self.cv=.75*self.cv+a/(4*512)
        z=G[1:-1].transpose(1,2,0)@G[2:].transpose(1,0,2)/15
        self.C=.75*self.C+.125*(z+z.swapaxes(1,2))
        w,u=np.linalg.eigh(self.C)
        self.U[0]=u[:,:,-1]*(w[:,-1:]>0)
        return p[0],pk,cs,isolated,(G,trace,a) if debug else None

def simulate(i):
    x=world(i);n=cfg(i)[1];t=cut(i);nb=t[-1]//32;ns=n//2-1
    c=Modes(i);p,q=directions(i)
    ticks=np.array([t0+v for t0,t1 in zip(t,t[1:]) for v in (0,31,32,(t1-t0)//2,t1-t0-2)])
    K=len(ticks);loss=np.zeros((9,nb));axes=np.zeros((9,nb,4));samples=np.empty((9,K,n))
    gains=np.empty((nb//16,4,ns));terms=np.empty((K,ns,4))
    mat=np.empty((K,ns-1,2,2,4));iso=np.zeros((nb,len(layers(n))))
    cross=np.zeros((nb//16,5))
    targets={j:frames(i,j)[1] for j in CONTROL}
    for l in range(0,len(x)-1,512):
        h=l+512;sl=slice(l//B,h//B);j=np.searchsorted(t[1:],l,side='right');u=l//512
        ids=np.flatnonzero((ticks>=l)&(ticks<h));idx=ticks[ids]-l
        T=c.base.T;mat[ids]=T[:,:2];data=x[l:h+1];gains[u]=c.gain()
        if j>=15:cross[u]=effect(T,c.U,gains[u],p,q)
        base,pk,terms[ids],solo,_=c.step(data,idx)
        if h!=t[j+1]:solo[15]+=solo[16]
        for k,s in enumerate(layers(n)):iso[sl,k]=solo[:16,s].sum(1)
        for m,y in zip([1,0,2,3,8,7,6],[base,*pk,np.zeros_like(base)]):
            samples[m,ids]=y[idx]
            diff=y-data[1:]
            if h==t[j+1]:diff[-1]=0
            loss[m,sl]=(diff**2).reshape(16,-1).sum(1)
            if j in targets:
                Q=targets[j]
                axes[m,sl,:len(Q)]=((diff@Q.T)**2).reshape(16,B,-1).sum(1)
    for m in (4,5):
        p=old.align.old.flat(x,m==4);samples[m]=p[ticks];p-=x[1:];p[t[1:]-1]=0
        loss[m]=(p**2).reshape(nb,-1).sum(1)
        for j,Q in targets.items():
            d=p[t[j]:t[j+1]]@Q.T
            axes[m,t[j]//B:t[j+1]//B,:len(Q)]=(d**2).reshape(-1,B,len(Q)).sum(1)
        del p
    np.testing.assert_allclose(loss[1]-loss[7],iso[:,-1],atol=1e-8)
    return dict(time=ticks,input=x[ticks],target=x[ticks+1],examples=samples,sampleT=mat,
                terms=terms,isolated=iso,gains=gains,cross=cross,loss=loss,axes=axes)

if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
