from pathlib import Path
import numpy as np,sys,hashlib,ctypes as ct,time
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
B=32
NAMES=['Share','Still','Traffic','Echo','Clear','Ordered','Pair','Full']
VISITS=['A','Text1','B','Ink1','Return','Text2','Ink2','Delay','Intact']
CONTROL=(0,2,4,7,8)
def cfg(i):return i//3,[8,32,128][i%3]
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([210000+k,n,key])
def cut(i):
    k,n=cfg(i);r=65536//n
    return np.cumsum([0,32768,r,32768,r,32768,r,r,32768,32768])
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

def perm(i,j):
    n=cfg(i)[1]
    return np.arange(n) if j==8 else rng(i,41 if j in (2,3) else 40).permutation(n)
def delayed(i,j):return i//3%2 if j==7 else -1
def angles(i):
    k,n=cfg(i)
    g=rng(i,20);a=g.uniform(np.pi/6,np.pi/3,n-2)*g.choice([-1,1],n-2)
    offset=np.full(n-2,np.pi/3);offset[-2:]=np.pi/2
    b=a+offset*rng(i,30).choice([-1,1],n-2)
    return a,b

def frames(i,j):
    a,b=angles(i)
    p=perm(i,j)
    return basis(a)[-2:,p],basis(b)[-2:,p]
def world(i):
    k,n=cfg(i);t=cut(i);x=np.empty((t[-1]+1,n))
    w=np.zeros((n,8));w[:-2,3:5]=rng(i,22).uniform(-np.pi,np.pi,(n-2,1))
    for j in CONTROL:
        P,Q=frames(i,j);d=delayed(i,j)
        z=rng(i,j).normal(size=(32770,n))[:,perm(i,j)]
        y=x[t[j]:t[j+1]];y[:]=z[2:]
        for out in range(2):
            start=1-int(1-out==d)
            u=z[start:start+32768]@P[1-out]
            y+=((2*out-1)*.8*u-.4*(z[2:]@Q[out]))[:,None]*Q[out]
    with np.load(SOURCE) as f:
        for a,b,v in [(1,5,np.unpackbits(f['text'][k])*2.-1),(3,6,f['ink'][k].flatten()/127.5-1)]:
            x[t[a]:t[a+1]],x[t[b]:t[b+1]]=v.reshape(2,-1,n)
    x[-1]=x[-2]
    return x,w
lib=ct.CDLL(str(BASE/'share.so'))
kernel=lib.train119
kernel.argtypes=[ct.c_int]*3+[ct.c_void_p]*12;kernel.restype=ct.c_double
def actions(tests):
    v=tests.argmin(-1)
    agree=(v[:,:,0]==v[:,:,1])&((tests==tests.min(-1,keepdims=True)).sum(-1)==1).all(-1)
    return v[:,:,0]*agree
def traffic(i,act):
    g=rng(i,50);a=np.zeros_like(act,dtype=np.int32);n=a.shape[1]
    for sl in [*layers(n)][1:]+[slice(n-2,n-1)]:
        for row,counts in zip(a[:,sl],(act[:,sl]>0).sum(1)):
            idx=g.permutation(len(row))[:counts];row[idx]=g.integers(1,3,size=counts)
    return a
def tree(i,x,w,m,probe,plan=None):
    n=len(w);ne=(len(x)-1)//512;nb=ne*16
    links=np.empty((ne+1,2*n),np.int32);log=np.empty((ne+1,n,8))
    p=np.empty((nb*B,n));q=np.empty_like(p)
    cost=np.zeros((nb,n));tests=np.zeros((ne,n,2,3))
    capture=np.full(nb,-1,np.int32);blocks,ind=np.unique(probe//B,return_inverse=True)
    capture[blocks]=np.arange(len(blocks));sample=np.empty((len(blocks),n,8))
    sched=np.zeros((ne,n),np.int32) if plan is None else plan
    truth=np.zeros((ne,4,n))
    if m in (4,5):
        for j,(l,h) in enumerate(zip(cut(i)//512,cut(i)[1:]//512)):
            truth[l:h]=np.vstack(frames(i,j));sched[l:h]=np.argsort(perm(i,j))
    args=[x,w,truth,sched,links,log,sample,capture,p,q,cost,tests]
    assert all(v.flags.c_contiguous and v.dtype in (np.float64,np.int32) for v in args)
    assert len(x)==ne*512+1
    err=kernel(n,ne,m,*(v.ctypes.data for v in args))
    assert 0<=err<1.e-11
    return p,q,log,cost,err,links,sample[ind],tests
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
    k,n=cfg(i);x,w=world(i);t=cut(i);nb=t[-1]//B;out={}
    probe=np.array([v for l,h in zip(t,t[1:]) for v in [l,l+31,l+32,(l+h)//2,h-2]])
    out['time']=probe
    def add(key,v):out.setdefault(key,[]).append(v)
    ok=np.ones(len(x)-1);ok[t[1:]-1]=0
    plan=None
    for m in range(8):
        if m<6:
            p,q,log,cost,worst,links,sample,tests=tree(i,x,w,m,probe,plan if m==2 else None)
            if m==0:plan=traffic(i,actions(tests))
            if m in (0,3,4):add('tests',tests[:,n//2:-1])
            add('links',links.astype(np.uint8));add('maps',log);add('samplemaps',sample);add('identity',worst)
            add('levels',np.stack([cost[:,sl].sum(1) for sl in [*layers(n),slice(-2,None)]],1))
            add('cutexamples',q[probe])
        else:p=flat(x,m==6)
        add('examples',p[probe])
        for y,tag in [(p,'')]+([(q,'cut')] if m<6 else []):
            delta=y-x[1:]
            proj=np.zeros((len(y),2))
            for j in CONTROL:
                sl=slice(t[j],t[j+1]);proj[sl]=delta[sl]@frames(i,j)[1].T
            add(tag+'loss',((delta**2).sum(1)*ok).reshape(nb,B).sum(1))
            add(tag+'axes',((proj**2)*ok[:,None]).reshape(nb,B,2).sum(1))
            if m<6 and not tag:
                np.testing.assert_allclose(cost.sum(1),(delta**2).reshape(nb,-1).sum(1),rtol=1.e-11,atol=1.e-11)
    return {k:np.array(v) for k,v in out.items()}
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
