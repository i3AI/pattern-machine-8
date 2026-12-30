from pathlib import Path
import sys,ctypes as ct,hashlib,time
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Learn','Frozen','Delay','Bank','Input','Joint','Global','Linear']
B=64
CUT=np.array([0,768,832,1600,1664,2432])
NB=int(CUT[-1]);T=NB*B
def cfg(i):return i//2,[32,64][i%2]
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def world(i):
    k,n=cfg(i);x=np.empty((T+1,n));start=np.zeros((n,173))
    with np.load(SOURCE) as f:
        for j,v in enumerate([np.unpackbits(f['text'][k])*2.-1,f['ink'][k].flatten()/127.5-1]):
            x[64*CUT[1+2*j]:64*CUT[2+2*j]]=np.resize(v,(4096,n))
    for r,a in enumerate(range(0,n,16)):
        rng=lambda j:np.random.default_rng([97000+k,r,j])
        def qr(j):
            q,v=np.linalg.qr(rng(j).normal(size=(16,9,9)))
            return q*np.sign(np.diagonal(v,axis1=-2,axis2=-1))[...,None,:]
        u=qr(22)
        start[a:a+16,:162]=np.stack([u,qr(21)@u.swapaxes(1,2)],axis=1).reshape(16,162)
        pol=rng(20).choice([-1.,1.],2)
        for j in (0,2,4):
            d=4+4*(r%2);w=4+4*((k+r+j//2)%2)
            l,h=B*CUT[j:j+2];s=h-l;g=rng(j)
            v=g.choice([-1.,1.],(s+20,16))
            t=np.arange(s)+20
            first=v[t-d-2,16-d]
            other=v[t-d-2,17-d]
            cue=v[t-w-2,14]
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
    f=getattr(ct.CDLL(str(BASE/'duration.so')),name)
    f.argtypes=[ct.c_int]*len(ints)+[ct.c_void_p]*len(args);f.restype=None
    assert all(a is None or a.flags.c_contiguous for a in args)
    f(*ints,*(a.ctypes.data if a is not None else None for a in args))
def schedule(i,steps=T):
    k,n=cfg(i);rng=lambda j:np.random.default_rng([97000+k,n,j])
    initial=rng(31).integers(1,B+1,n).astype('i');perm=rng(32).permutation(n)
    p=np.zeros((steps,n),'u1')
    call('timing',[n,steps],initial,p)
    t=np.arange(steps)[:,None]+1
    return initial,perm,np.stack([p,p[:,perm],p[:,-np.arange(n)],(t-initial)%B==0,p,np.broadcast_to(t%B==0,p.shape)])
def angles(i,m):
    k,n=cfg(i)
    c=np.vstack([np.random.default_rng([97000+k,r,41]).uniform(-.8,.8,(16,12)) for r in range(n//16)])
    if m in [2,3]:c.fill(0)
    if m in [4,6,7]:c.fill(1)
    return np.stack([c,np.sqrt(1-c*c)],-1)
def queries(i,x):
    k,n=cfg(i)
    spec=[];label=[]
    for j,(l,h) in enumerate(zip(CUT[:-1:2],CUT[1::2])):
        for b in ((np.r_[l:l+8,h-32:h]*64)[:,None]+np.arange(12,64,16)).flat:
            for r in range(n//16):
                d=4+4*(r%2);w=4+4*((k+r+j)%2)
                e=16*r+16
                pol=np.random.default_rng([97000+k,r,20]).choice([-1.,1.],2)[0]
                spec.append([b,r,d,w,b-max(d,w)-2])
                label.append([x[b-d-2,e-d],x[b-d-2,e-d+1],x[b-w-2,e-2],x[b+1,e%n],pol])
    sp=np.array(spec,'i')
    times,sp[:,4]=np.unique(sp[:,4],return_inverse=True)
    return sp,np.array(label),times
def train(m,x,start,initial,fire,times):
    n=len(start);p=np.empty((len(x)-1,n));slots=np.full(len(x),-1,'i')
    slots[times]=np.arange(len(times))
    saved=np.full((len(times),n*209),np.nan)
    call('train106',[n,len(p),m],fire,x,start,initial,p,slots,saved)
    assert np.isfinite(p).all() and np.isfinite(saved).all()
    return p,saved
def probe(n,m,x,initial,sp,saved):
    out=np.full((len(sp),18),np.nan)
    call('ask106',[n,m,len(sp)],x,initial,sp,saved,out)
    assert np.isfinite(out[:,:8]).all()
    assert np.isfinite(out[:,8:16]).all()==(m in [0,5])
    assert np.array_equal(np.isfinite(out[:,16:]).all(1),sp[:,2]==sp[:,3])
    return np.nan_to_num(out)
def simulate(i):
    k,n=cfg(i)
    x,start=world(i);first,_,fire=schedule(i);fire=fire[0].copy()
    sp,label,times=queries(i,x)
    loss=[];wrong=[];examples=[];cases=[];maps=[]
    for m in range(8):
        init=angles(i,m)
        p,saved=train(m,x,start,init,fire,times)
        cases.append(probe(n,m,x,init,sp,saved))
        if m in [0,5]:
            # Record the snapshot of each section at its own query start.
            groups=np.arange(n//16)
            ix=sp[:,4].reshape(-1,len(groups))
            maps.append(saved[:,173*n:].reshape(len(times),len(groups),16,36)[ix,groups,:,:24])
        del saved
        e=(p-x[1:])**2;w=(p>=0)!=(x[1:]>=0)
        e[B*CUT[1:]-1]=0;w[B*CUT[1:]-1]=0
        loss.append(e.reshape(NB,B,n).sum(1))
        wrong.append(w.reshape(NB,B,n).sum(1).astype('u1'))
        examples.append(p[:,[0,6,14,16]])
    p=np.stack(examples);t=[]
    for l,h in zip(B*CUT[:-1],B*CUT[1:]-1):
        t.extend([l,l+63,l+64,l+511,h-1])
        for col in (0,3):
            diff=(p[0,l:h,col]-x[l+1:h+1,[0,6,14,16][col]])**2-(p[1,l:h,col]-x[l+1:h+1,[0,6,14,16][col]])**2
            t.extend([l+diff.argmax(),l+diff.argmin()])
    return dict(fire=np.packbits(fire,axis=0),first=first,times=times,spec=sp,label=label,
        loss=loss,wrong=wrong,cases=cases,maps=maps,t=t,x=x[t][:,[0,6,14,16]],
        y=x[np.array(t)+1][:,[0,6,14,16]],p=p[:,t])
def job(i):
    clock=time.monotonic()
    np.savez_compressed(path(i),**simulate(i))
    print(i,cfg(i),round(time.monotonic()-clock,1),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
