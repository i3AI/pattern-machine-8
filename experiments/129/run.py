from pathlib import Path
import numpy as np,sys,time,ctypes as ct,importlib.util
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('benefit',BASE.parent/'128'/'run.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
old,align,src,cfg,WIDTHS,DOMAINS=base.old,base.align,base.src,base.cfg,base.WIDTHS,base.DOMAINS
NAMES=['Duplex','Root','Near','Fixed','Wire Duplex','Wire Root','Wire Near','Wire Fixed']
VISITS,FIELDS,cut=base.VISITS,base.FIELDS,base.cut
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([310000+k,n,key])
for module in (base,base.prev,src,src.prior,src.stream123,src.stream123.source,old,align,old.express):
    module.cfg=cfg;module.rng=rng
def far(i):
    n=cfg(i)[1]
    return rng(i,601).integers(n//16,size=2)+[0,n//16]
def world(i):
    x,kind,wire,signs,coin=base.world(i)
    a,b=cut(i)[3:5];u,v=far(i)
    z=x[a:b].reshape(b-a,-1,8)
    z[:,[u,v],6:]=z[:,[v,u],6:]*signs[[v,u],2:]*signs[[u,v],2:]
    return x,kind,wire,signs,coin
lib=ct.CDLL(str(BASE/'duplex.so')).duplex129
lib.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*13
lib.restype=ct.c_double
def reverse(M):
    # Exterior evidence X pairs with N, exterior remaining error Y with M.
    return M[:,:,::-1].reshape(*M.shape[:-1],2,4).swapaxes(-3,-1).reshape(M.shape)
def down(R,C,M):
    V=reverse(M)
    z=V[0]@V[1].swapaxes(-1,-2)
    C*=.75;C+=.125*(z+z.swapaxes(-1,-2))
    u=np.linalg.eigh(C)[1].swapaxes(-1,-2)[:,:,::-1,:][:,:,:2]
    out=align.choose(R,u,'Align')
    missing=(C==0).all(axis=(-2,-1))
    out[missing]=R[missing]
    return np.ascontiguousarray(out)
class Agent(base.Agent):
    def __init__(self,i,m):
        super().__init__(i,2 if m<4 else 10)
        self.route=m%4
        r=self.n//2-2
        self.R=np.ascontiguousarray(np.linalg.qr(rng(i,610).normal(size=(r,2,4,4)))[0][:,:,:2])
        if self.route==2:self.R.fill(0)
        self.C=np.zeros((r,2,4,4))
    def step(self,data,coin,wire,debug=False):
        if self.route==1:return super().step(data,coin,wire,debug)
        n=self.n;r=n//2-2
        tr=self.tree;M=np.zeros((2,r,2,4,8));out=np.empty((512,10,n))
        args=[data,coin,tr.T,tr.W,tr.cv,tr.last,tr.prev,M,self.state,out,wire,None,self.R]
        assert data.shape==(512,n) and coin.shape==(512,n//2) and wire.shape==(n,)
        assert all(a is None or a.dtype==np.float64 and a.flags.c_contiguous for a in args)
        err=lib(n,self.m,*(a.ctypes.data if a is not None else None for a in args))
        assert 0<=err<1e-9
        self.M=M/256
        tr.T=align.update(tr.T,tr.cov,self.M,0,None)
        if self.route==0:self.R=down(self.R,self.C,self.M)
        return out
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def regions(j,n,kind,i):
    if j==3:
        a=np.arange(n//2)%4;a[far(i)*4+3]=4;return a
    if j==7:return np.arange(n//2)//(n//4)
    if j%2:return np.arange(n//2)%4
    return np.repeat(kind,2)
def simulate(i):
    x,kind,wire,signs,coin=world(i);n=len(x[0]);t=cut(i);nb=len(x)//32
    ticks=np.array([l+v for l,h in zip(t,t[1:]) for v in (0,31,32,(h-l)//2,h-l-1)])
    records=np.empty((8,len(ticks),10,n))
    totals=np.zeros((8,nb,5,4));credit=np.zeros((nb,5,2,5))
    count=np.zeros((nb,5),int)
    for m in range(8):
        c=Agent(i,m)
        for l in range(0,len(x),512):
            sl=slice(l//32,l//32+16);j=np.searchsorted(t[1:],l,side='right')
            data=x[l:l+512];r=c.step(data,coin[l:l+512],wire[j])
            ids=np.flatnonzero((ticks>=l)&(ticks<l+512));records[m,ids]=r[ticks[ids]-l]
            u,p,bid,mask,raw,slope,q,inside,d,pending=r.transpose(1,0,2)
            e=(data-p)**2
            def paired(a):return a[:,::2]+a[:,1::2]
            res=np.stack([paired(e),paired(e*(1-mask)),mask[:,::2],paired(mask*wire[j])],2)
            kinds=regions(j,n,kind,i)
            if not m:
                a=np.stack([slope,q,inside,d*d,pending],2).reshape(512,n//2,2,5)
            for b in range(kinds.max()+1):
                keep=kinds==b
                totals[m,sl,b]=res[:,keep].reshape(16,-1,4).sum(1)
                if not m:
                    count[sl,b]=keep.sum()*32
                    credit[sl,b]=a[:,keep].reshape(16,-1,2,5).sum(1)
    return dict(far=far(i),time=ticks,target=x[ticks],coin=coin[ticks],kind=kind,wire=wire,signs=signs,
                samples=records,totals=totals,credit=credit,count=count)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
