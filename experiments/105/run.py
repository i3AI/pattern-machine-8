from pathlib import Path
import sys,ctypes as ct,hashlib,time
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Input','Pulse','Mute','Global','Linear']
B=64
CUT=np.array([0,768,832,1600,1664,2432])
NB=int(CUT[-1]);T=NB*B
def cfg(i):return i//2,[16,80][i%2]
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def world(i):
    k,n=cfg(i);x=np.empty((T+1,n));start=np.zeros((n,173))
    with np.load(SOURCE) as f:
        for j,v in enumerate([np.unpackbits(f['text'][k])*2.-1,f['ink'][k].flatten()/127.5-1]):
            x[64*CUT[1+2*j]:64*CUT[2+2*j]]=np.resize(v,(4096,n))
    for r,a in enumerate(range(0,n,16)):
        rng=lambda j:np.random.default_rng([96000+k,r,j])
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
            other=v[t-d-2,17-d]
            cue=v[t-d-2,14]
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
    f=getattr(ct.CDLL(str(BASE/'query.so')),name)
    f.argtypes=[ct.c_int]*len(ints)+[ct.c_void_p]*len(args);f.restype=None
    assert all(a is None or a.flags.c_contiguous for a in args)
    f(*ints,*(a.ctypes.data if a is not None else None for a in args))
def schedule(i,steps=T):
    k,n=cfg(i);rng=lambda j:np.random.default_rng([96000+k,n,j])
    initial=rng(31).integers(1,B+1,n).astype('i');perm=rng(32).permutation(n)
    p=np.zeros((steps,n),'u1')
    call('timing',[n,steps],initial,p)
    t=np.arange(steps)[:,None]+1
    return initial,perm,np.stack([p,p[:,perm],p[:,-np.arange(n)],(t-initial)%B==0,p,np.broadcast_to(t%B==0,p.shape)])
def times():
    return np.concatenate([((np.r_[l:l+8,h-32:h]*64)[:,None]+np.arange(0,64,16)).flatten()
             for l,h in zip(CUT[:-1:2],CUT[1::2])])
def train(m,x,start,fire,origins):
    n=len(start);p=np.empty((len(x)-1,n));slots=np.full(len(x),-1,'i')
    # A private observation at t can be the last label of an update at
    # t-1. Snapshot the parameters used at t-1 and advance only the state.
    capture=np.unique(np.maximum(origins-1,0))
    slots[capture]=np.arange(len(capture))
    saved=np.full((len(capture),n,173),np.nan)
    call('train105',[n,len(p),m],fire,x,start,p,slots,saved)
    assert np.isfinite(p).all() and np.isfinite(saved).all()
    saved=saved[np.searchsorted(capture,np.maximum(origins-1,0))]
    active=origins>0
    old=saved[active]
    if len(old):
        u=old[:,:,164:].copy()
        u[:,:,0]=x[origins[active]-1]
        u[:,:,5:]=np.roll(u[:,:,5:],1,axis=1)
        q=old[:,:,:162].reshape(len(old),n,2,9,9)
        z=np.einsum('bsij,bsj->bsi',q[:,:,0],u)
        if m!=4:z[:,:,0]=abs(z[:,:,0])
        y=np.einsum('bsij,bsj->bsi',q[:,:,1],z)
        np.testing.assert_allclose(p[origins[active]-1],old[:,:,162]*y[:,:,0]+old[:,:,163],atol=1e-12,rtol=1e-12)
        saved[active,:,164:]=y
    return p,saved
def question(x,t,d,j):
    # 0,1: recovery and swapped. 2,3: selector control and swapped.
    # 4,5: source control and reversed cue. 6: short control.
    n=x.shape[1];h=3 if j==6 else d+3
    buf=np.zeros((len(t),h,n))
    buf[:,0]=x[t]
    if j<2:buf[:,1:]=x[t[:,None]+np.arange(1,h)]
    if j<4:
        a,b=14,-1
        buf[:,0,14::16]=0
        if j%2:
            u,v=16-d,17-d
            buf[:,0,u::16],buf[:,0,v::16]=x[t,v::16],x[t,u::16]
    elif j<6:
        a,b=16-d,17-d
        buf[:,0,a::16]=buf[:,0,b::16]=0
        if j==5:buf[:,0,14::16]*=-1
    else:
        a,b=4,-1;buf[:,0,4::16]=0
    return buf,6 if j==6 else 0,a,b
def ask(m,saved,buf,end,a,b):
    count,h,n=buf.shape
    out=np.zeros((count,n//16,7))
    call('ask105',[n,count,int(m==4),h,end,a,b],saved,buf,out)
    assert np.isfinite(out).all()
    return out
def labels(i,x,t,d):
    k,n=cfg(i);e=np.arange(16,n+1,16)%n
    pol=np.array([np.random.default_rng([96000+k,r,20]).choice([-1.,1.],2) for r in range(n//16)])
    return np.stack([x[t,16-d::16],x[t,17-d::16],x[t,14::16],x[(t+d+3)[:,None],e],
        x[t,4::16],x[t+3,6::16],*[np.broadcast_to(v,(len(t),len(e))) for v in pol.T]],-1)
def job(i):
    clock=time.monotonic();k,n=cfg(i)
    x,start=world(i);first,_,fire=schedule(i);fire=fire[0].copy()
    t0=times();stretches=[slice(160*j,160*j+160) for j in range(3)]
    label=np.concatenate([labels(i,x,t0[s],d) for s,d in zip(stretches,[4,8,4])])
    loss=[];wrong=[];examples=[];cases=[]
    for m in range(5):
        p,saved=train(m,x,start,fire,t0)
        q=np.concatenate([np.stack([ask(m,saved[s],*question(x,t0[s],d,j)) for j in range(7)],2)
                          for s,d in zip(stretches,[4,8,4])])
        cases.append(q)
        e=(p-x[1:])**2;w=(p>=0)!=(x[1:]>=0)
        e[B*CUT[1:]-1]=0;w[B*CUT[1:]-1]=0
        loss.append(e.reshape(NB,B,n).sum(1))
        wrong.append(w.reshape(NB,B,n).sum(1).astype('u1'))
        examples.append(p[:,[0,6,14]])
    p=np.stack(examples);t=[]
    for l,h in zip(B*CUT[:-1],B*CUT[1:]-1):
        diff=(p[0,l:h,0]-x[l+1:h+1,0])**2-(p[3,l:h,0]-x[l+1:h+1,0])**2
        t.extend([l,l+63,l+64,l+511,h-1,l+diff.argmax(),l+diff.argmin()])
    np.savez_compressed(path(i),fire=np.packbits(fire,axis=0),first=first,origin=t0,label=label,
        loss=loss,wrong=wrong,cases=cases,t=t,x=x[t][:,[0,6,14]],
        y=x[np.array(t)+1][:,[0,6,14]],p=p[:,t])
    print(i,n,round(time.monotonic()-clock,1),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
