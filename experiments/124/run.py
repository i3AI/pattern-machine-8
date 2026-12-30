from stream124 import *
import ctypes as ct,time
B=32
NAMES=['Parent','Plain','Broadcast','Broken','Short','Pair','Zero','Full','Base']
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
lib=ct.CDLL(str(BASE/'teach.so')).teach124
lib.argtypes=[ct.c_int]+[ct.c_void_p]*6;lib.restype=None

def sym(a,b):
    z=a@b.swapaxes(-1,-2)
    return (z+z.swapaxes(-1,-2))*.5
def context(s,m,shuffle):
    root=s.shape[1]-1
    parent=(root//2+1)+np.arange(root)//2
    if m==2:parent[:]=root
    if m==3:s=s[shuffle]
    v=s[:,parent]
    z=v-v.mean(0)
    scale=np.sqrt((z*z).mean(0))
    return np.divide(z,scale,out=np.zeros_like(z),where=(np.ptp(v,axis=0)>0)&(scale>0))
def extra(M,w):
    a=(M*w[:,:,None,None,None])
    return sym(a[::2].mean(0),a[1::2].mean(0))
def update(C,T):
    u=np.linalg.eigh(C)[1].swapaxes(-1,-2)[:,:,::-1]
    candidate=np.concatenate((u[:,0,:2],u[:,1]),axis=1).reshape(T.shape)
    R=align.choose(T,candidate,'Align')
    missing=(C==0).all(axis=(-2,-1))[:,[0,1,1]]
    R[missing]=T[missing]
    return np.ascontiguousarray(R)
class Capture(old.Cascade):
    def step(self,data,ticks,debug=False):
        self.initial=self.last.copy();self.previous=self.prev.copy()
        out=super().step(data,ticks,debug)
        self.g=out[3];self.ordinary=out[-1]
        return out
class Network(prior.Modes):
    def __init__(self,i,m):
        super().__init__(i)
        self.base=Capture(i);self.method=m;self.gen=rng(i,182)
    def observe(self,x,ticks,debug=False):
        n=x.shape[1];r=n//2-2;c=self.base;m=self.method
        T=c.T;U=self.U[0].copy()
        base,pk,terms,_,(G,trace,_)=self.step(x,ticks,True)
        s=np.einsum('sj,tsj->ts',U,G[:-1])
        if m!=1 or debug:
            M=np.zeros((16,r,2,4,8))
            args=[T,trace,c.g,c.initial,c.previous,M]
            assert all(k.flags.c_contiguous and k.dtype==np.float64 for k in args)
            lib(n,*(k.ctypes.data for k in args))
            M/=32
            if debug:
                np.testing.assert_allclose(M.reshape(2,8,r,2,4,8).mean(1),c.ordinary/256,atol=1e-10)
                np.testing.assert_array_equal(c.previous,c.prev)
                self.debug=(G,s,M,trace)
            if m==4:
                c.cov+=.25*(sym(M[:-1],M[1:]).mean(0)-sym(*c.ordinary/256))
            elif m!=1:
                shuffle=self.gen.permutation(16) if m==3 else None
                c.cov+=.25*extra(M,context(s,m,shuffle))
            if m!=1:c.T=update(c.cov,T)
        return pk[0],base,terms,s

def retained(T,p,q,half):
    out=[]
    for k,a in enumerate((p,q)):
        v=prior.project(T,a,k).reshape(2,-1,4)
        if half:v=v[np.arange(2),[-3,-2]]
        else:v=v[:,-1]
        out.append((v*v).sum(1).mean())
    return out

def simulate(i):
    x=world(i);n=cfg(i)[1];t=cut(i);nb=t[-1]//32;ns=n//2-1
    ticks=np.array([t0+v for t0,t1 in zip(t,t[1:]) for v in (0,31,32,(t1-t0)//2,t1-t0-2)])
    K=len(ticks);loss=np.zeros((9,nb));axes=np.zeros((9,nb,4));samples=np.empty((9,K,n))
    terms=np.empty((K,ns,4));mat=np.empty((5,K,ns-1,2,2,4))
    states=np.empty((5,nb,3));length=np.zeros((5,nb//16,2))
    targets={j:frames(i,j) for j in CONTROL}
    def record(m,y,data,sl,j,ids,idx,end):
        samples[m,ids]=y[idx]
        diff=y-data[1:]
        if end:diff[-1]=0
        loss[m,sl]=(diff**2).reshape(16,-1).sum(1)
        if j in targets:
            Q=targets[j][1]
            axes[m,sl,:len(Q)]=((diff@Q.T)**2).reshape(16,B,-1).sum(1)
    for m in range(5):
        c=Network(i,m)
        for l in range(0,len(x)-1,512):
            h=l+512;sl=slice(l//B,h//B);j=np.searchsorted(t[1:],l,side='right');u=l//512
            ids=np.flatnonzero((ticks>=l)&(ticks<h));idx=ticks[ids]-l
            T=c.base.T;mat[m,ids]=T[:,:2];data=x[l:h+1]
            if j>=18:length[m,u]=retained(T,*targets[j],j>=21)
            y,base,v,s=c.observe(data,idx)
            states[m,sl]=s[:,-3:]
            record(m,y,data,sl,j,ids,idx,h==t[j+1])
            if not m:
                terms[ids]=v
                record(8,base,data,sl,j,ids,idx,h==t[j+1])
                record(6,np.zeros_like(base),data,sl,j,ids,idx,h==t[j+1])
    for m in (5,7):
        p=align.old.flat(x,m==5);samples[m]=p[ticks];p-=x[1:];p[t[1:]-1]=0
        loss[m]=(p**2).reshape(nb,-1).sum(1)
        for j,(_,Q) in targets.items():
            d=p[t[j]:t[j+1]]@Q.T
            axes[m,t[j]//B:t[j+1]//B,:len(Q)]=(d**2).reshape(-1,B,len(Q)).sum(1)
        del p
    return dict(time=ticks,input=x[ticks],target=x[ticks+1],examples=samples,sampleT=mat,
                terms=terms,states=states,retained=length,loss=loss,axes=axes)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
