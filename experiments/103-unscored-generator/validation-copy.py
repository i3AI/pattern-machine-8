from pathlib import Path
import sys,ctypes as ct,hashlib,time
import numpy as np
BASE=Path(__file__).resolve().parent.parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Pulse','Permute','Mirror','Independent','Mute','Global','Private']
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
        rng=lambda j:np.random.default_rng([94000+k,r,j])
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
    f=getattr(ct.CDLL(str(BASE/'timing.so')),name)
    f.argtypes=[ct.c_int]*len(ints)+[ct.c_void_p]*len(args);f.restype=None
    assert all(a is None or a.flags.c_contiguous for a in args)
    f(*ints,*(a.ctypes.data if a is not None else None for a in args))
def schedule(i,steps=T):
    k,n=cfg(i);rng=lambda j:np.random.default_rng([94000+k,n,j])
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
def deadlines(fire):
    t=np.arange(len(fire),dtype='i')[:,None]
    return np.minimum.accumulate(np.where(fire,t,len(fire))[::-1],axis=0)[::-1]
def reach(f,m,t,ends,d,lag):
    # Backtrack all possible paths of lag steps with exactly d public steps.
    n=f.shape[1];end=f[t[:,None],ends]
    state={0:end<len(f)}
    for a in range(lag):
        out={}
        for h,valid in state.items():
            site=(ends-h)%n
            here=f[(t-a)[:,None],site]
            if lag-a>d-h:
                out[h]=out.get(h,False)|(valid&(here==f[(t-a-1)[:,None],site]))
            if h<d:
                up=f[(t-a-1)[:,None],(site-1)%n]
                ok=(up==here) if m==5 else ((up>here)&(up<len(f)))
                out[h+1]=out.get(h+1,False)|(valid&ok)
        state=out
    return state[d]
def access(m,fire):
    n=fire.shape[1];ends=np.arange(0,n,16)
    count=np.zeros((NB,5),'i');valid=np.zeros(NB,'i')
    if m in [4,6]:return count
    f=deadlines(fire)
    for j,d in [(0,4),(2,8),(4,4)]:
        l,h=B*CUT[j:j+2];t=np.arange(l+d+2,h-1)
        def test(dist,lag):return reach(f,m,t,ends,dist,lag)
        x=test(d,d+2);y=test(d-1,d+1+int(j!=2));c=test(2,2 if j==2 else d+2)
        z=reach(f,m,t,ends+6,2,2)
        for r,e in enumerate([x,y,c,x&y&c,z]):
            count[:,r]+=np.bincount(t//B,weights=e.sum(1),minlength=NB).astype('i')
    return count
def job(i):
    clock=time.monotonic();k,n=cfg(i)
    x,start=world(i);first,perm,fire=schedule(i)
    loss=[];wrong=[];opportunity=[];examples=[]
    for m in range(7):
        f=fire[min(m,5)]
        p=compute(m,x,start,f)[0]
        opportunity.append(access(m,f))
        e=(p-x[1:])**2;w=(p>=0)!=(x[1:]>=0)
        e[B*CUT[1:]-1]=0;w[B*CUT[1:]-1]=0
        loss.append(e.reshape(NB,B,n).sum(1))
        wrong.append(w.reshape(NB,B,n).sum(1).astype('u1'))
        examples.append(p[:,[0,6,14]])
    p=np.stack(examples);t=[]
    for l,h in zip(B*CUT[:-1],B*CUT[1:]-1):
        diff=(p[0,l:h,0]-x[l+1:h+1,0])**2-(p[1,l:h,0]-x[l+1:h+1,0])**2
        t.extend([l,l+63,l+64,l+511,h-1,l+diff.argmax(),l+diff.argmin()])
    np.savez_compressed(path(i),fire=np.packbits(fire,axis=1),first=first,perm=perm,
        loss=loss,wrong=wrong,access=opportunity,t=t,x=x[t][:,[0,6,14]],
        y=x[np.array(t)+1][:,[0,6,14]],p=p[:,t])
    print(i,n,round(time.monotonic()-clock,1),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
