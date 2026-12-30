from pathlib import Path
import sys,ctypes as ct,hashlib,time
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Span','RandomPlane','Input','Public','Shift','Late','Pulse','Mute','Global','Private']
B=64
CUT=np.array([0,768,832,1600,1664,2432])
NB=int(CUT[-1]);T=NB*B
def cfg(i):return i//3,[16,48,80][i%3]
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def world(i):
    k,n=cfg(i);x=np.empty((T+1,n));start=np.zeros((n,173))
    with np.load(SOURCE) as f:
        for j,v in enumerate([np.unpackbits(f['text'][k])*2.-1,f['ink'][k].flatten()/127.5-1]):
            x[64*CUT[1+2*j]:64*CUT[2+2*j]]=np.resize(v,(4096,n))
    for r,a in enumerate(range(0,n,16)):
        rng=lambda j:np.random.default_rng([95000+k,r,j])
        def qr(j):
            q,v=np.linalg.qr(rng(j).normal(size=(16,9,9)))
            return q*np.sign(np.diagonal(v,axis1=-2,axis2=-1))[...,None,:]
        u=qr(22)
        start[a:a+16,:162]=np.stack([u,qr(21)@u.swapaxes(1,2)],axis=1).reshape(16,162)
        pol=rng(20).choice([-1.,1.],2)
        for j,d in [(0,4),(2,8),(4,4)]:
            l,h=B*CUT[j:j+2];s=h-l;g=rng(j)
            v=g.choice([-1.,1.],(s+20,16))
            t=np.arange(s)+20
            first=v[t-d-2,16-d]
            other=v[t-d-1-int(j!=2),17-d]
            cue=v[t-(2 if j==2 else d+2),14]
            src=np.stack([np.where(cue>0,first,other),v[t-2,4]],1)
            flip=np.where(g.random((s,2))<.1,-1,1)
            v[21:,[0,6]]=(src*pol*flip)[:-1]
            x[l:h,a:a+16]=v[20:]
    # Each 16-site section ends at the NEXT multiple of 16.
    for j in (0,2,4):
        l,h=B*CUT[j:j+2]
        x[l:h,::16]=np.roll(x[l:h,::16],1,axis=1)
    start[:,162]=.1;x[-1]=x[-2]
    return x,start
def call(name,ints,*args):
    f=getattr(ct.CDLL(str(BASE/'lesson.so')),name)
    f.argtypes=[ct.c_int]*len(ints)+[ct.c_void_p]*len(args);f.restype=None
    assert all(a is None or a.flags.c_contiguous for a in args)
    f(*ints,*(a.ctypes.data if a is not None else None for a in args))
def schedule(i,steps=T):
    k,n=cfg(i);rng=lambda j:np.random.default_rng([95000+k,n,j])
    initial=rng(31).integers(1,B+1,n).astype('i');perm=rng(32).permutation(n)
    p=np.zeros((steps,n),'u1')
    call('timing',[n,steps],initial,p)
    t=np.arange(steps)[:,None]+1
    return initial,perm,np.stack([p,p[:,perm],p[:,-np.arange(n)],(t-initial)%B==0,p,np.broadcast_to(t%B==0,p.shape)])
def compute(m,x,start,fire,debug=False):
    steps,n=fire.shape
    p=np.empty((steps,n))
    log=np.zeros((steps,n,173)) if debug else None
    sample=np.zeros((steps,n,9)) if debug else None
    if m==6:
        a=np.full(n,.1);b=np.zeros(n)
        for j in range(0,steps,B):
            v=x[j:j+B];p[j:j+B]=a*v+b;e=x[j+1:j+B+1]-p[j:j+B]
            a+=.2*np.clip((e*v).mean(0),-.5,.5);b+=.2*np.clip(e.mean(0),-.5,.5)
    else:
        call('learn103',[n,steps,m],fire,x,start,p,log,sample)
    assert np.isfinite(p).all()
    return p,log,sample
def planes(i):
    k,n=cfg(i);v=np.random.default_rng([95000+k,n,33]).normal(size=(n,9))
    return v/np.linalg.norm(v,axis=1,keepdims=True)
def local(m,x,start,fire,plane,debug=False):
    steps,n=fire.shape
    p=np.empty((steps,n));stats=np.zeros(((steps+63)//64,10))
    trace=np.full((steps,n,10),-1.) if debug else None
    log=np.zeros((steps,n,173)) if debug else None
    call('local104',[n,steps,m],fire,x,start,plane,p,stats,log,trace)
    assert np.isfinite(p).all() and np.isfinite(stats).all()
    return p,stats,log,trace
def oracle(x,start):
    n=len(start);p=np.empty((T,n))
    slots=np.full(NB,-1,'i')
    slots[np.concatenate([np.arange(h-32,h) for h in CUT[1::2]])]=np.arange(96)
    tape=np.empty((96,n,63,32));w=np.empty((96,n,173))
    call('global104',[n,NB],x,start,slots,p,tape,w)
    return p,tape,w
def diagnostic(tape,w,plane):
    # Tensors by block, site, origin and feature. For each site test its
    # local update and the immediate update at its predecessor one tick back.
    u=tape[...,:9];z=tape[...,9:18];m=tape[...,23:27];s=tape[...,27:28];g=tape[...,28:]
    U=w[...,:81].reshape(*w.shape[:2],9,9)
    V=w[...,81:162].reshape(*w.shape[:2],9,9)
    public=np.concatenate([m,np.stack([m[...,i]*m[...,j] for i in range(4) for j in range(i,4)],-1),m**3],-1)
    rand=np.where((u*plane[None,:,None,:]).sum(-1,keepdims=True)<0,-1.,1.)
    def back(r):
        a=r@V[...,5:,:];a[...,0:1]*=s
        return a
    def sq(a):return np.sum(a*a,axis=(-1,-2))
    def impact(r):
        a=back(r)
        here=sq(r.swapaxes(-1,-2)@z)+sq(a.swapaxes(-1,-2)@u)
        prev=np.roll((a@U[...,5:])[:,:,1:],-1,axis=1)
        other=prev@V[...,5:,:];other[...,:1]*=s[:,:,:-1]
        up=sq(prev.swapaxes(-1,-2)@z[:,:,:-1])+sq(other.swapaxes(-1,-2)@u[:,:,:-1])
        return np.stack([sq(r),here,np.roll(up,1,axis=1)],-1)
    out=[impact(g)]
    for f in (np.concatenate([u,s*u],-1),np.concatenate([u,rand*u],-1),u,public):
        q,d,_=np.linalg.svd(f,full_matrices=False)
        q=q*(d>1e-10*d[...,:1])[...,None,:]
        out.append(impact(g-q@(q.swapaxes(-1,-2)@g)))
    out=np.stack(out)
    assert np.isfinite(out).all() and out[1,...,1].sum()<1.e-15*out[0,...,1].sum()
    return out
def job(i):
    clock=time.monotonic();k,n=cfg(i)
    x,start=world(i);first,_,fire=schedule(i);fire=fire[0].copy()
    plane=planes(i);loss=[];wrong=[];stats=[];examples=[]
    for m in range(10):
        if m<6:
            p,a,_,_=local(m,x,start,fire,plane)
            stats.append(a)
        elif m==8:
            p,tape,w=oracle(x,start)
            diag=diagnostic(tape,w,plane)
            del tape,w
        else:p=compute({6:0,7:4,9:6}[m],x,start,fire)[0]
        assert np.isfinite(p).all()
        e=(p-x[1:])**2;w=(p>=0)!=(x[1:]>=0)
        e[B*CUT[1:]-1]=0;w[B*CUT[1:]-1]=0
        loss.append(e.reshape(NB,B,n).sum(1))
        wrong.append(w.reshape(NB,B,n).sum(1).astype('u1'))
        examples.append(p[:,[0,6,14]])
    p=np.stack(examples);t=[]
    for l,h in zip(B*CUT[:-1],B*CUT[1:]-1):
        diff=(p[0,l:h,0]-x[l+1:h+1,0])**2-(p[5,l:h,0]-x[l+1:h+1,0])**2
        t.extend([l,l+63,l+64,l+511,h-1,l+diff.argmax(),l+diff.argmin()])
    np.savez_compressed(path(i),fire=np.packbits(fire,axis=0),first=first,plane=plane,
        loss=loss,wrong=wrong,stats=stats,diag=diag,t=t,x=x[t][:,[0,6,14]],
        y=x[np.array(t)+1][:,[0,6,14]],p=p[:,t])
    print(i,n,round(time.monotonic()-clock,1),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
