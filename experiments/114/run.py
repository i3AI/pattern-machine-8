from pathlib import Path
import numpy as np,sys,hashlib,ctypes as ct,time
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
B=32
NAMES=['Joint','Target','Evidence','Private','Lag','Fixed','Haar','Told','Pair','Full']
VISITS=['A','Text1','B','Ink1','Return','Text2','Ink2']
def cfg(i):return i//3,[8,32,128][i%3]
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([160000+k,n,key])
def cut(i):
    k,n=cfg(i);r=65536//n
    return np.cumsum([0,8192,r,8192,r,8192,r,r])
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def layers(n):
    off=0
    while n>2:
        yield slice(off,off+n//2)
        n//=2;off+=n
def basis(a):
    n=a.shape[-1]+2
    v=np.broadcast_to(np.eye(n),a.shape[:-1]+(n,n));parts=[]
    for sl in layers(n):
        c=np.cos(a[...,sl,None]);s=np.sin(a[...,sl,None])
        l=v[...,::2,:];r=v[...,1::2,:]
        parts.append(c*r-s*l);v=c*l+s*r
    return np.concatenate(parts+[v],axis=-2)
def world(i):
    k,n=cfg(i);t=cut(i);x=np.empty((t[-1]+1,n))
    w=np.zeros((n,4));w[:-2,3]=rng(i,22).uniform(-np.pi,np.pi,n-2)
    true=np.zeros((t[-1]//B,n));laws=[]
    for key in (20,21):
        g=rng(i,key);a=g.uniform(np.pi/6,np.pi/3,n-2)*g.choice([-1,1],n-2)
        laws.append(a)
    true[:,:-2]=laws[0];true[t[2]//B:t[4]//B,:-2]=laws[1]
    beta=np.empty(n-2)
    for h,sl in enumerate(layers(n)):beta[sl]=.8*(-1)**h
    for j in (0,2,4):
        z=rng(i,j).normal(size=(8192,n));z[1:]*=.6
        for b in range(1,len(z)):
            z[b,:-2]+=z[b-1,:-2]*beta
            z[b,-2]-=.8*z[b-1,-1];z[b,-1]+=.8*z[b-1,-2]
        x[t[j]:t[j+1]]=z@basis(laws[int(j==2)])
    with np.load(SOURCE) as f:
        for a,b,v in [(1,5,np.unpackbits(f['text'][k])*2.-1),(3,6,f['ink'][k].flatten()/127.5-1)]:
            x[t[a]:t[a+1]],x[t[b]:t[b+1]]=v.reshape(2,-1,n)
    x[-1]=x[-2]
    return x,w,true
kernel=ct.CDLL(str(BASE/'delegate.so')).train114
kernel.argtypes=[ct.c_int]*3+[ct.c_void_p]*8;kernel.restype=ct.c_double
def tree(x,w,true,m,debug=False):
    n=len(w);nb=(len(x)-1)//B
    w=w.copy()
    if m==6:w[:-2,3]=np.pi/4
    log=np.empty((nb+1,n,4));grad=np.empty((nb,n,4)) if debug else None
    p=np.empty((nb*B,n));q=np.empty_like(p);cost=np.zeros((nb,n))
    args=[x,w,true,log,grad,p,q,cost]
    assert all(v is None or (v.dtype==np.float64 and v.flags.c_contiguous) for v in args)
    err=kernel(n,nb,m,*(None if v is None else v.ctypes.data for v in args))
    assert 0<=err<1.e-11
    return p,q,log,cost,err,grad
def flat(x,pair):
    n=x.shape[1];p=np.empty_like(x[:-1]);w=np.zeros((n,2 if pair else n));b=np.zeros(n)
    for l in range(0,len(p),B):
        X=x[l:l+B];Y=x[l+1:l+1+B];P=p[l:l+B]
        if pair:
            z=X.reshape(B,-1,2)
            P[:]=np.einsum('bki,kji->bkj',z,w.reshape(-1,2,2)).reshape(B,n)+b
        else:P[:]=X@w.T+b
        e=Y-P
        if pair:g=np.einsum('bki,bkj->kij',e.reshape(B,-1,2),z).reshape(n,2)
        else:g=e.T@X
        div=B if pair else max(n,B)
        w+=.12*np.clip(g/div,-1,1);b+=.12*np.clip(e.sum(0)/div,-1,1)
    return p
def directions(theta):
    n=theta.shape[1]+2
    v=np.ones((len(theta),2))
    for sl in reversed(list(layers(n))):
        a=theta[:,sl]
        v=np.stack([v*np.cos(a),v*np.sin(a)],axis=2).reshape(len(v),-1)
    return v.reshape(len(v),2,n//2)
def simulate(i):
    k,n=cfg(i);x,w,true=world(i);t=cut(i);nb=len(true);out={}
    probe=np.array([v for l,h in zip(t,t[1:]) for v in [l,l+31,l+32,(l+h)//2,h-2]])
    out['time']=probe
    def add(key,v):out.setdefault(key,[]).append(v)
    u=directions(true[:,:-2]);ok=np.ones(len(x)-1);ok[t[1:]-1]=0
    for m in range(10):
        if m<8:
            p,q,log,cost,worst,_=tree(x,w,true,m)
            add('maps',log);add('identity',worst)
            add('levels',np.stack([cost[:,sl].sum(1) for sl in [*layers(n),slice(-2,None)]],1))
            v=directions(log[:-1,:-2,3])
            add('alignment',((u*v).sum(2)**2).mean(1))
            add('cutexamples',q[probe])
        else:p=flat(x,m==8)
        add('examples',p[probe])
        for y,tag in [(p,'')]+([(q,'cut')] if m<8 else []):
            delta=y-x[1:]
            proj=np.einsum('btki,bki->btk',delta.reshape(nb,B,2,n//2),u)
            add(tag+'loss',((delta**2).sum(1)*ok).reshape(nb,B).sum(1))
            add(tag+'top',((proj**2).sum(2)*ok.reshape(nb,B)).sum(1))
            if m<8 and not tag:
                np.testing.assert_allclose(cost.sum(1),(delta**2).reshape(nb,-1).sum(1),rtol=1.e-11,atol=1.e-11)
    return {k:np.array(v) for k,v in out.items()}
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
