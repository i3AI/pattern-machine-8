from pathlib import Path
import numpy as np
import ctypes as ct, sys, hashlib, time
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Outcome','Error','Echo','Shift','Prior','Rank','Moves','Fixed','Lag','Told']
VISITS=['A','Text','B','Ink','Return']
B=64; M=8; L=B*M
def cfg(i):return i//2,[16,64][i%2]
def rng(i,j):
    k,n=cfg(i)
    return np.random.default_rng([150000+k,n,j])
def cut(i):
    k,n=cfg(i);r=131072//(n*L)
    return np.cumsum([0,128,r,128,r,128])
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def world(i):
    k,n=cfg(i);c=cut(i);x=np.empty((L*c[-1]+1,n))
    with np.load(SOURCE) as f:
        for j,v in [(1,np.unpackbits(f['text'][k])*2.-1),(3,f['ink'][k].flatten()/127.5-1)]:
            x[L*c[j]:L*c[j+1]]=v.reshape(-1,n)
    pol=rng(i,20).choice([-1.,1.],n)
    for j in (0,2,4):
        v=x[L*c[j]:L*c[j+1]];g=rng(i,j)
        v[:2]=g.choice([-1.,1.],(2,n))
        # Follow the independent trajectories in a co-moving frame.
        s=1 if j!=2 else -1
        a=np.where(g.random(v[2:].shape)<.1,-1.,1.)*pol
        for h in (0,1):
            ix=(np.arange(n)+s*np.arange(1,len(v)//2)[:,None])%n
            z=np.take_along_axis(a[h::2],ix,axis=1)
            np.put_along_axis(v[2+h::2],ix,np.cumprod(z,axis=0)*v[h],axis=1)
    x[-1]=x[-2]
    def qr(j):
        q,r=np.linalg.qr(rng(i,j).normal(size=(n,9,9)))
        return q*np.sign(np.diagonal(r,axis1=-2,axis2=-1))[:,None,:]
    u=qr(22);init=np.zeros((n,173));init[:,162]=.1
    init[:,:162]=np.stack([u,qr(21)@u.swapaxes(1,2)],1).reshape(n,-1)
    g=rng(i,25);pairs=np.stack([g.permutation(n) for _ in range(c[-1])]).reshape(c[-1],-1,2)
    return x,init,pairs
cpu=ct.CDLL(str(BASE/'meet.so')).meet
cpu.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;cpu.restype=None
def meet(v,state,m=1,seed=None):
    p=np.empty((len(v)-1,len(state)));r=np.empty_like(p)
    assert len(p)%B==0
    args=[v,state,p,r]
    assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in args)
    if seed is not None:assert seed.shape==p.shape and seed.flags.c_contiguous and seed.dtype==np.float64
    mode=9 if seed is not None else m if m in (0,2,3) else 1
    cpu(len(state),len(p),mode,*(a.ctypes.data for a in args),None if seed is None else seed.ctypes.data)
    return p,r
def lag(v,pairs):
    n=v.shape[2];a,b=pairs.T
    # Each pair affects up to four directed edges, once per distinct sender.
    edge=np.stack([(a-1)%n,a,(b-1)%n,b],1);edge.sort(axis=1)
    ok=np.diff(edge,axis=1,prepend=-1)!=0
    post=lambda z:np.where(z==a[:,None],b[:,None],np.where(z==b[:,None],a[:,None],z))
    e=(edge+1)%n
    def score(q,h):
        src=v[:,:-2,q];dst=v[:,2:,h]
        return (abs((src*dst).sum((0,1)))*ok).sum(1)
    return score(post(edge),post(e))-score(edge,e)
def votes(v,p,r,pairs,m):
    n=len(pairs)*2
    x=v[:-1].reshape(M,B,n)
    if m==8:return lag(x,pairs)
    a,b=pairs.T
    req=r.reshape(M,B,n)[:,1:]
    prior=p.reshape(M,B,n)[:,:-1]
    z=prior if m==4 else prior+req
    return ((z[:,:,a]-z[:,:,b])*(x[:,1:,b]-x[:,1:,a])).sum((0,1))
KEYS=['exact','error','outcome','energy','tangent','interaction','nonlinear']
def trial(v,state,pair):
    v=v[:65];u=v.copy();a,b=pair
    u[1:-1,[a,b]]=u[1:-1,[b,a]]
    p,r=meet(v,state.copy(),1);_,back=meet(v,state.copy(),0)
    q,_=meet(u,state.copy())
    d=(u-v)[:-1];e=(u-v)[1:];dp=q-p;y=v[1:]
    exact=.5*(((y-p)**2).sum()-((u[1:]-q)**2).sum())
    forward=(p*e).sum();err=forward+(r*d).sum();out=forward+(back*d).sum()
    energy=(dp*(p+.5*dp)).sum()
    inter=(e*dp).sum();rem=(y*dp-back*d).sum()
    np.testing.assert_allclose(exact,out+inter+rem-energy,atol=1e-9,rtol=1e-9)
    return [exact,err,out,energy,out-err,inter,rem]
def simulate(i):
    x,start,pairs=world(i);c=cut(i);n=len(start);nm=c[-1];out={}
    def add(k,a):out.setdefault(k,[]).append(a)
    g=rng(i,26)
    for m,name in enumerate(NAMES):
        state=start.copy();perm=rng(i,24).permutation(n)
        probes=[];pre=[]
        at=[];vote=[];flags=[];loss=[];bad=[];examples=[];saved=[]
        for t,pair in enumerate(pairs):
            if m==9:perm=(-np.arange(n))%n if c[2]<=t<c[3] else np.arange(n)
            if t in c:saved.append(state.copy())
            at.append(perm.copy())
            v=np.ascontiguousarray(x[t*L:(t+1)*L+1,perm])
            if m<2 and t in [a+j for a in (0,c[2]) for j in (0,32,64,96)]:
                pre.append(state.copy());probes.append(trial(v,state,pair[0]))
            p,r=meet(v,state,m)
            d=(p-v[1:])**2;w=(p>=0)!=(v[1:]>=0)
            if t+1 in c:d[-1]=0;w[-1]=False
            loss.append(d.reshape(M,-1).sum(1));bad.append(w.reshape(M,-1).sum(1))
            examples.append(p[[0,63,64,510]][:,np.argsort(perm)[:4]])
            s=votes(v,p,r,pair,m) if m in (0,1,2,3,4,5,8) else np.zeros(n//2)
            flag=g.permutation(out['flags'][0][t]) if m==6 else s>0
            if m==5:
                flag=np.zeros(n//2,bool)
                flag[np.argsort(-s,kind='stable')[:out['flags'][0][t].sum()]]=True
            a,b=pair[flag].T
            perm[a],perm[b]=perm[b],perm[a]
            flags.append(flag);vote.append(s)
        if m<2:
            add('pre',np.stack(pre));add('probes',np.array(probes))
        add('state',np.stack(saved+[state]));add('at',np.array(at,'u1'))
        add('flags',np.stack(flags));add('vote',np.stack(vote))
        add('loss',np.concatenate(loss));add('bad',np.concatenate(bad))
        add('examples',np.stack(examples))
    return {k:np.stack(v) for k,v in out.items()}
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,1),flush=True)
