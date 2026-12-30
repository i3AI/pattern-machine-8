from pathlib import Path
import numpy as np,sys,hashlib,ctypes as ct,time
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
B=32
NAMES=['Receive','Short','Smooth','Alternating','Present','Bypass','Static','Supply','Pair','Full']
VISITS=['A','Text1','B','Ink1','Return','Text2','Ink2','Fast','Window','Flip']
def cfg(i):return i//3,[8,32,128][i%3]
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([200000+k,n,key])
def cut(i):
    k,n=cfg(i);r=65536//n
    return np.cumsum([0,32768,r,32768,r,32768,r,r,32768,32768,32768])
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
def delayed(i,j):
    return -1 if j==7 else (i//3%2)^int(j==2)
def sign(i,j):return 1-2*((i//3%2)^int(j==9))
def angles(i):
    k,n=cfg(i)
    g=rng(i,20);a=g.uniform(np.pi/6,np.pi/3,n-2)*g.choice([-1,1],n-2)
    offset=np.full(n-2,np.pi/3);offset[-2:]=np.pi/2
    b=a+offset*rng(i,30).choice([-1,1],n-2)
    return a,b
def frames(i):
    a,b=angles(i)
    return basis(a)[-2:],basis(b)[-2:]
def world(i):
    k,n=cfg(i);t=cut(i);x=np.empty((t[-1]+1,n))
    w=np.zeros((n,13));w[:-2,3:5]=rng(i,22).uniform(-np.pi,np.pi,(n-2,1))
    P,Q=frames(i)
    for j in (0,2,4,7):
        d=delayed(i,j)
        z=rng(i,j).normal(size=(32770,n))
        y=x[t[j]:t[j+1]];y[:]=z[2:]
        for out in range(2):
            start=1-int(1-out==d)
            u=z[start:start+32768]@P[1-out]
            y+=((2*out-1)*.8*u-.4*(z[2:]@Q[out]))[:,None]*Q[out]
    for j in (8,9):
        z=rng(i,j).normal(size=(32777,n))
        y=x[t[j]:t[j+1]];y[:]=z[9:]
        for out in range(2):
            u=z@P[1-out]
            vec=u[8:-1]
            if 1-out==delayed(i,j):
                vec=sum(sign(i,j)**(h-1)*u[8-h:-1-h] for h in range(1,9))/np.sqrt(8)
            y+=((2*out-1)*.8*vec-.4*(z[9:]@Q[out]))[:,None]*Q[out]
    with np.load(SOURCE) as f:
        for a,b,v in [(1,5,np.unpackbits(f['text'][k])*2.-1),(3,6,f['ink'][k].flatten()/127.5-1)]:
            x[t[a]:t[a+1]],x[t[b]:t[b+1]]=v.reshape(2,-1,n)
    x[-1]=x[-2]
    return x,w,None
kernel=ct.CDLL(str(BASE/'receive.so')).train118
kernel.argtypes=[ct.c_int]*3+[ct.c_void_p]*8;kernel.restype=ct.c_double
def initial(i,w,m):
    w=w.copy();n=len(w)
    if m in (2,3):w[:-1,7]=.8 if m==2 else -.8
    if m==7:w[:-2,3:5]=np.column_stack(angles(i))
    return w
def tree(x,w,m,debug=False):
    n=len(w);nb=(len(x)-1)//B
    assert nb%16==0
    log=np.empty((nb+1,n,13));trace=np.zeros((nb*B,n,7)) if debug else None
    p=np.empty((nb*B,n));q=np.empty_like(p);e=np.empty_like(p)
    cost=np.zeros((nb,n))
    args=[x,w,log,trace,p,q,e,cost]
    assert all(v is None or (v.dtype==np.float64 and v.flags.c_contiguous) for v in args)
    err=kernel(n,nb,m,*(None if v is None else v.ctypes.data for v in args))
    assert 0<=err<1.e-11
    return p,q,e,log,cost,err,trace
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
def simulate(i):
    k,n=cfg(i);x,w,_=world(i);t=cut(i);nb=t[-1]//B;out={}
    probe=np.array([v for l,h in zip(t,t[1:]) for v in [l,l+31,l+32,(l+h)//2,h-2]])
    out['time']=probe
    def add(key,v):out.setdefault(key,[]).append(v)
    _,Q=frames(i);ok=np.ones(len(x)-1);ok[t[1:]-1]=0
    for m in range(10):
        if m<8:
            p,q,e,log,cost,worst,_=tree(x,initial(i,w,m),m)
            add('eraseexamples',e[probe])
            add('maps',log[::16].copy());add('samplemaps',log[probe//B]);add('identity',worst)
            add('levels',np.stack([cost[:,sl].sum(1) for sl in [*layers(n),slice(-2,None)]],1))
            add('cutexamples',q[probe])
        else:p=flat(x,m==8)
        add('examples',p[probe])
        for y,tag in [(p,'')]+([(q,'cut'),(e,'erase')] if m<8 else []):
            delta=y-x[1:]
            proj=delta@Q.T
            add(tag+'loss',((delta**2).sum(1)*ok).reshape(nb,B).sum(1))
            add(tag+'axes',((proj**2)*ok[:,None]).reshape(nb,B,2).sum(1))
            if m<8 and not tag:
                np.testing.assert_allclose(cost.sum(1),(delta**2).reshape(nb,-1).sum(1),rtol=1.e-11,atol=1.e-11)
    return {k:np.array(v) for k,v in out.items()}
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
