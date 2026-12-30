from pathlib import Path
import numpy as np,sys,hashlib,ctypes as ct,time,importlib.util
BASE=Path(__file__).resolve().parent
sys.path.insert(1,str(BASE.parent/'120'))
spec=importlib.util.spec_from_file_location('align',BASE.parent/'120'/'run.py')
align=importlib.util.module_from_spec(spec);spec.loader.exec_module(align)
cfg,groups,frames=align.cfg,align.groups,align.frames
NAMES=['Local','Level','Pool','Shuffle','All','Top','Zero','Pair','Full']
VISITS=align.VISITS+['Patch','Switch','Again']
CONTROL=align.CONTROL+(12,)
B=32
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([230000+k,n,key])
align.rng=rng
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def cut(i):
    t=align.cut(i)
    return np.r_[t,t[-1]+np.array([16384,32768,65536])]
def active(i,j):
    length=cfg(i)[1]//4;a=np.zeros(length,bool)
    a[rng(i,80).permutation(length)[:length//2]]=True
    return a if j==10 else ~a
def world(i):
    n=cfg(i)[1];t=cut(i)
    x=np.empty((t[-1]+1,n))
    x[:t[10]]=align.world(i)[0][:-1]
    for j in (10,11):
        a=np.repeat(active(i,j),4);z=rng(i,j).normal(size=(16384,n))
        v=z[:,a].copy()
        for h in range(1,len(z)):v[h]=.8*v[h-1]+.6*v[h]
        z[:,a]=v;x[t[j]:t[j+1]]=z
    P,Q=frames(i,12);z=rng(i,12).normal(size=(32770,n))[:,align.perm(i,12)]
    y=x[t[12]:t[13]];y[:]=z[2:]
    for j in range(2):
        u=z[1:-1]@P[1-j]
        y+=((2*j-1)*.8*u-.4*(z[2:]@Q[j]))[:,None]*Q[j]
    x[-1]=x[-2]
    return x
kernel=ct.CDLL(str(BASE/'express.so')).express121
kernel.argtypes=[ct.c_int]+[ct.c_void_p]*12;kernel.restype=None
def express(x,T,W,last,perm,C,V):
    n=x.shape[1];ns=n//2-1
    prod=np.empty((16,ns,2));gains=np.empty((16,6,ns))
    p=np.empty((6,512,n));loss=np.zeros((6,16,ns))
    tail=np.zeros((ns,2))
    args=[x,T,W,last,perm,C,V,prod,gains,p,loss,tail]
    assert all(v.flags.c_contiguous and v.dtype==(np.int32 if v is perm else np.float64) for v in args)
    kernel(n,*(a.ctypes.data for a in args))
    return p,prod,gains,loss,tail
def simulate(i):
    n=cfg(i)[1];ns=n//2-1;r=ns-1;x=world(i);t=cut(i);ne=t[-1]//512;nb=ne*16
    probe=np.array([v for l,h in zip(t,t[1:]) for v in [l,l+31,l+32,(l+h)//2,h-2]])
    S=[*groups(n),slice(r,r+1)];L=len(S)
    prod=np.empty((nb,ns,2));gains=np.empty((nb,6,ns));levels=np.empty((6,nb,L))
    examples=np.empty((9,len(probe),n));loss=np.zeros((9,nb));axes=np.zeros((9,nb,4))
    T=align.start(i);W=np.zeros((n,9));C=np.zeros(ns);V=np.zeros(ns)
    last=np.zeros(2*n-4);prev=np.zeros((r,4));cov=np.zeros((r,2,4,4))
    mat=np.empty((len(probe),*T.shape));weights=np.empty((len(probe),n,9));memory=np.empty((len(probe),len(last)))
    crossing=np.empty((len(VISITS),ns,2))
    sh=rng(i,81);order=np.arange(n,dtype=np.int32);worst=0.
    control={j:frames(i,j)[1] for j in CONTROL}
    for e in range(ne):
        l=e*512;h=l+512;sl=slice(l//B,h//B);j=np.searchsorted(t[1:],l,side='right')
        data=x[l:h+1];p=np.empty((512,n));q=np.empty_like(p);initial=last.copy()
        log,M,cost,rot,comp,_,identity=align.epoch(data,order,T,W,last,prev,p,q)
        perm=np.stack([sh.permutation(ns) for b in range(16)]).astype(np.int32)
        y,prod[sl],gains[sl],charges,tail=express(data,T,log,initial,perm,C,V)
        np.testing.assert_array_equal(y[4],p)
        err=y-data[None,1:];raw=(err**2).sum(2).reshape(6,16,B).sum(-1)
        zero=(data[1:]**2).sum(1).reshape(16,B).sum(-1)
        point=2*gains[sl]*prod[sl,None,:,0]-gains[sl]**2*prod[sl,None,:,1]
        worst=max(worst,identity,np.max(abs(charges.sum(-1)-raw)/(1+raw)),np.max(abs(zero-raw-point.sum(-1).T)/(1+raw)))
        assert worst<1e-10
        loss[:6,sl]=raw;loss[6,sl]=zero
        levels[:,sl]=np.stack([charges[:,:,s].sum(-1) for s in S],axis=-1)
        if j in control:
            Q=control[j]
            for ix,a in enumerate([*err,-data[1:]]):
                rows=((a@Q.T)**2).reshape(16,B,len(Q))
                if h==t[j+1]:rows[-1,-1]=0
                axes[ix,sl,:len(Q)]=rows.sum(1)
        if h==t[j+1]:
            crossing[j]=tail
            loss[:6,h//B-1]-=(err[:,-1]**2).sum(1)
            loss[6,h//B-1]-=(data[-1]**2).sum()
        for a in np.flatnonzero(probe//512==e):
            b=probe[a]-l;examples[:6,a]=y[:,b];examples[6,a]=0
            mat[a]=T;weights[a]=log[b//B]
            if b<B:memory[a]=initial
            else:
                v=memory[a];v[:n]=data[b//B*B-1]
                for k in range(r):v[n+2*k:n+2*k+2]=T[k,0]@v[4*k:4*k+4]
        T=align.update(T,cov,M,0,None)
    for m in (7,8):
        p=align.old.flat(x,m==7);examples[m]=p[probe];p-=x[1:];p[t[1:]-1]=0
        loss[m]=(p**2).sum(1).reshape(nb,B).sum(1)
        for j,Q in control.items():
            proj=p[t[j]:t[j+1]]@Q.T
            axes[m,t[j]//B:t[j+1]//B,:len(Q)]=(proj**2).reshape(-1,B,len(Q)).sum(1)
        del p
    return dict(time=probe,input=x[probe],target=x[probe+1],examples=examples,
                sampleT=mat,sampleW=weights,memory=memory,identity=np.array(worst),
                products=prod,crossing=crossing,gains=gains,levels=levels,loss=loss,axes=axes)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
