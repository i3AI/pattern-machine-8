from pathlib import Path
import numpy as np,sys,hashlib,ctypes as ct,time
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
B=32
NAMES=['Align','Sign','Match','Spin','Fixed','Ordered','One','Pair','Full']
VISITS=['A','Text1','B','Ink1','Return','Text2','Ink2','Delay','Intact','Over']
CONTROL=(0,2,4,7,8,9)
def cfg(i):return i//3,[8,32,128][i%3]
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([220000+k,n,key])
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
    P,Q=basis(a)[-2:],basis(b)[-2:]
    if j==9:
        n=len(p);g=rng(i,60).normal(size=(2,n//2,2))
        P,Q=np.vstack([P,0*P]),np.vstack([Q,0*Q])
        for h in range(2):
            s=slice(h*n//2,(h+1)*n//2)
            u=np.linalg.qr(np.column_stack((P[h,s],Q[h,s],g[h])))[0]
            P[2+h,s],Q[2+h,s]=u[:,2],u[:,3]
    return P[:,p],Q[:,p]
def world(i):
    k,n=cfg(i);t=cut(i);x=np.empty((t[-1]+1,n))
    w=np.zeros((n,8));w[:-2,3:5]=rng(i,22).uniform(-np.pi,np.pi,(n-2,1))
    for j in CONTROL:
        P,Q=frames(i,j);d=delayed(i,j)
        z=rng(i,j).normal(size=(32770,n))[:,perm(i,j)]
        y=x[t[j]:t[j+1]];y[:]=z[2:]
        for out in range(len(P)):
            start=1-int((out^1)==d)
            u=z[start:start+32768]@P[out^1]
            y+=((2*(out%2)-1)*.8*u-.4*(z[2:]@Q[out]))[:,None]*Q[out]
    with np.load(SOURCE) as f:
        for a,b,v in [(1,5,np.unpackbits(f['text'][k])*2.-1),(3,6,f['ink'][k].flatten()/127.5-1)]:
            x[t[a]:t[a+1]],x[t[b]:t[b+1]]=v.reshape(2,-1,n)
    x[-1]=x[-2]
    return x,w

import importlib.util
from frames import choose
spec=importlib.util.spec_from_file_location('prev',BASE.parent/'119'/'run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
kernel=ct.CDLL(str(BASE/'plane.so')).plane120
kernel.argtypes=[ct.c_int]+[ct.c_void_p]*14;kernel.restype=ct.c_double

def epoch(x,order,T,w,last,prev,p,q,debug=False):
    n=x.shape[1];r=n//2-2
    W=np.empty((16,n,9));M=np.zeros((2,r,2,4,8));cost=np.zeros((16,n))
    rot=np.empty(n);comp=np.empty(n);trace=np.empty((512,r,8)) if debug else None
    args=[x,order,T,w,last,prev,W,p,q,rot,comp,cost,M,trace]
    assert all(v is None or (v.flags.c_contiguous and v.dtype==(np.int32 if v is order else np.float64)) for v in args)
    assert x.shape==(513,n) and T.shape==(r,3,2,4) and len(last)==2*n-4
    err=kernel(n,*(a.ctypes.data if a is not None else None for a in args))
    assert 0<=err<1e-10
    np.testing.assert_allclose(comp,p[0],rtol=1e-11,atol=1e-11)
    return W,M/256,cost,rot,comp,trace,err

def start(i):
    r=cfg(i)[1]//2-2
    U=np.linalg.qr(rng(i,70).normal(size=(r,4,4)))[0]
    return np.ascontiguousarray(np.concatenate((U[:,:2],U),1).reshape(r,3,2,4))
def update(T,C,M,m,g):
    if m==4:return T
    z=M[0]@M[1].swapaxes(-1,-2)
    C*=.75;C+=.125*(z+z.swapaxes(-1,-2))
    u=np.linalg.eigh(C)[1].swapaxes(-1,-2)[:,:,::-1]
    candidate=np.concatenate((u[:,0,:2],u[:,1]),axis=1).reshape(T.shape)
    method=NAMES[m] if m in (1,2) else 'Align'
    R=choose(T,candidate,method)
    if m==3:
        t=g.uniform(0,2*np.pi,(len(T),3))
        c,s=np.cos(t),np.sin(t)
        R=np.stack([c,-s,s,c],axis=-1).reshape(t.shape+(2,2))@R
    missing=(C==0).all(axis=(-2,-1))[:,[0,1,1]]
    R[missing]=T[missing]
    return np.ascontiguousarray(R)

def groups(n):
    return list(layers(n//2))

def orders(i,m):
    n=cfg(i)[1]
    return np.stack([np.argsort(perm(i,j)) if m==5 else np.arange(n) for j in range(len(VISITS))]).astype(np.int32)

def tree(i,x,m,probe):
    n=x.shape[1];r=n//2-2;T=start(i);C=np.zeros((r,2,4,4));g=rng(i,71)
    w=np.zeros((n,9));last=np.zeros(2*n-4);prev=np.zeros((r,4))
    ne=(len(x)-1)//512;p=np.empty((512*ne,n));q=np.empty_like(p)
    rot=np.empty((ne,n));comp=np.empty_like(rot);identity=0
    costs=np.zeros((ne*16,n));motion=np.empty((ne,r,3,2))
    mat=np.empty((len(probe),*T.shape));weights=np.empty((len(probe),n,9));memory=np.empty((len(probe),len(last)))
    ords=orders(i,m);bounds=cut(i)[1:]
    for e in range(ne):
        l=512*e;h=l+512;sl=slice(l,h)
        order=ords[np.searchsorted(bounds,l,side='right')]
        ids=np.flatnonzero(probe//512==e)
        if len(ids):
            mat[ids]=T
            memory[ids[probe[ids]%512<32]]=last
        W,M,cost,rot[e],comp[e],_,err=epoch(x[l:h+1],order,T,w,last,prev,p[sl],q[sl])
        if len(ids):weights[ids]=W[probe[ids]//B%16]
        identity=max(identity,err);costs[e*16:(e+1)*16]=cost
        R=update(T,C,M,m,g)
        motion[e,:,:,0]=((R-T)**2).sum((-2,-1))
        motion[e,:,:,1]=((R.swapaxes(-1,-2)@R-T.swapaxes(-1,-2)@T)**2).sum((-2,-1))
        T=R
    for a,t in enumerate(probe):
        if t%512>=32:
            # Previous sample under the same frame, at the start of this weight block
            v=memory[a];v[:n]=x[t//B*B-1,ords[np.searchsorted(bounds,t,side='right')]]
            for j in range(r):v[n+2*j:n+2*j+2]=mat[a,j,0]@v[4*j:4*j+4]
    movement=np.stack([motion[:,s].mean(1) for s in groups(n)],1)
    levels=np.stack([costs[:,2*s.start:2*s.stop].sum(1) for s in groups(n)]+[costs[:,-4:].sum(1)],1)
    return p,q,dict(sampleT=mat,sampleW=weights,memory=memory,levels=levels,
                   identity=identity,motion=movement),rot,comp

def mask(i):
    ok=np.ones(cut(i)[-1]);ok[cut(i)[1:]-1]=0
    return ok
def simulate(i):
    k,n=cfg(i);x,w=world(i);t=cut(i);nb=t[-1]//B;out={}
    probe=np.array([v for l,h in zip(t,t[1:]) for v in [l,l+31,l+32,(l+h)//2,h-2]])
    out['time']=probe;out['input']=x[probe];out['target']=x[probe+1]
    def add(key,v):out.setdefault(key,[]).append(v)
    ok=mask(i)
    for m in range(9):
        if m<6:
            p,q,record,rot,comp=tree(i,x,m,probe)
            for key,v in record.items():add(key,v)
            add('cutexamples',q[probe])
            if m==0:out['boundary']=np.stack((p[::512],rot,comp))
        elif m==6:
            single=old.tree(i,x,w,1,probe)
            p=single[0];out['oneW']=single[6];out['oneIdentity']=single[4]
            del single
        else:p=old.flat(x,m==7)
        add('examples',p[probe])
        for y,tag in [(p,'')]+([(q,'cut')] if m<6 else []):
            delta=y-x[1:]
            proj=np.zeros((len(y),4))
            for j in CONTROL:
                sl=slice(t[j],t[j+1]);Q=frames(i,j)[1]
                proj[sl,:len(Q)]=delta[sl]@Q.T
            add(tag+'loss',((delta**2).sum(1)*ok).reshape(nb,B).sum(1))
            add(tag+'axes',((proj**2)*ok[:,None]).reshape(nb,B,4).sum(1))
            if m<6 and not tag:
                np.testing.assert_allclose(record['levels'].sum(1),(delta**2).reshape(nb,-1).sum(1),rtol=1.e-10,atol=1.e-10)
            del delta
        del p,y
        if m<6:del q
    return {k:np.array(v) for k,v in out.items()}
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
