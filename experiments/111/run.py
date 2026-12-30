from pathlib import Path
import sys,ctypes as ct,hashlib,time
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Graded','Visit','Block','Random','Fixed','Passive']
B=64
CUT=np.array([0,1024,1088,1856,1920,2688])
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
        rng=lambda j:np.random.default_rng([130000+k,r,j])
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

POINTS=np.r_[512,CUT[1:]]*64
PROBES=np.arange(64,4160,16)
VISITS=['Practice','First','Text','Long','Ink','Return']
def goal(i):
    k,n=cfg(i)
    return np.array([np.random.default_rng([130000+k,r,110,0]).choice([-1,1]) for r in range(n//16)])
def polarity(i):
    k,n=cfg(i)
    return np.array([np.random.default_rng([130000+k,r,20]).choice([-1,1],2)[0] for r in range(n//16)])
def plan(i,x):
    k,n=cfg(i);g=n//16
    f=np.zeros((T,g,8),'i1');var=np.zeros((T,g),'i1')
    dist=np.zeros(T,'i');base=goal(i)
    for j,d in [(0,4),(2,8),(4,4)]:
        l,h=CUT[j:j+2]*64;u=max(512*64,l);v=h-d-3
        dist[u:v]=d
        f[u:u+64,:,7]=1
        f[l:h,:,0]=base*(-1 if j==2 else 1)
        for r in range(g):
            rng=lambda b:np.random.default_rng([130000+k,r,110,j,b])
            var[l:h,r]=rng(1).choice([-1,1],h-l)
            for b in (2,3,4,5):
                f[l:h,r,b-1]=rng(b).integers(2,size=h-l) if b%2==0 else rng(b).choice([-1,1],h-l)
            f[l:h,r,5]=rng(6).random(h-l)<.25
            e=16*(r+1)
            z=np.where(x[u:v,e-2]>0,x[u:v,e-d],x[u:v,e-d+1])
            f[u:v,r,6]=(x[u+d+3:h,e%n]*z).astype('i1')
    return dist,f,var
def common(i,j):
    k,n=cfg(i);s=4160
    x=np.empty((s,n));pol=polarity(i)
    ties=np.empty((256,n//16,3),'i1')
    for r in range(n//16):
        rng=lambda b:np.random.default_rng([130000+k,r,110,b+j])
        g=rng(70)
        v=g.choice([-1.,1.],(s+20,16));t=np.arange(s)+20
        a=np.where(v[t-6,14]>0,v[t-6,12],v[t-6,13])
        b=v[t-2,4]
        pi=np.random.default_rng([130000+k,r,20]).choice([-1,1],2)
        flip=np.where(g.random((s,2))<.1,-1,1)
        v[21:,[0,6]]=(np.column_stack((a,b))*pi*flip)[:-1]
        x[:,16*r:16*r+16]=v[20:]
        g=rng(90)
        ties[:,r]=np.column_stack((g.integers(2,size=256),g.choice([-1,1],256),g.choice([-1,1],256)))
    x[:,::16]=np.roll(x[:,::16],1,axis=1)
    return x,ties
def call(name,ints,*args):
    f=getattr(ct.CDLL(str(BASE/'regulate.so')),name)
    f.argtypes=[ct.c_int]*len(ints)+[ct.c_void_p]*len(args);f.restype=None
    assert all(a.flags.c_contiguous for a in args)
    f(*ints,*(a.ctypes.data for a in args))
def uniforms(i):
    k,n=cfg(i);u=np.zeros((T,n//16))
    for j in (0,2,4):
        l,h=CUT[j:j+2]*B
        for r in range(n//16):
            u[l:h,r]=np.random.default_rng([130000+k,r,111,j,1]).random(h-l)
    return u

def scramble(i,flags,mode):
    k,n=cfg(i);p=np.zeros_like(flags)
    for j,d in [(0,4),(2,8),(4,4)]:
        l,h=CUT[j:j+2]*B;l=max(l,512*B);h-=d+3
        for r in range(n//16):
            g=np.random.default_rng([130000+k,r,111,j,mode+1])
            step=h-l if mode==1 else B
            for u in range(l,h,step):
                w=slice(u,min(h,u+step))
                p[w,r]=g.permutation(flags[w,r])
    return p

def live(m,raw,start,dist,f,uniform,reversal,points=POINTS):
    n=raw.shape[1];t=len(raw)-1
    assert t%64==0 and len(dist)>=t and raw.dtype==start.dtype==np.float64
    assert start.shape==(n,173) and f.shape[1:]==(n//16,8)
    assert uniform.shape==reversal.shape==(t,n//16)
    assert uniform.dtype==np.float64 and reversal.dtype==np.uint8
    x=raw.copy()
    p=np.empty((t,n));s=np.zeros((t,n//16,2))
    act=np.zeros_like(s,dtype='i1')
    marks=np.full(t,-1,'i');marks[points-1]=np.arange(len(points))
    snap=np.empty((len(points),n,173))
    call('graded111',[n,t,m],x,start,dist,f,uniform,reversal,p,s,act,marks,snap)
    assert all(np.isfinite(v).all() for v in [snap,s,p])
    return x,p,s,act,snap
def probe(x,snap):
    t,n=x.shape
    marks=np.full(t,-1,'i');marks[PROBES]=np.arange(len(PROBES))
    s=snap.copy();s[:,164:]=0
    p=np.empty_like(x);a=np.empty((len(PROBES),n//16,2));c=np.empty(a.shape[:-1])
    call('probe110',[n,t],x,s,marks,p,a,c)
    return p,a,c
def groups(a):
    return np.stack([v.mean(-1) for v in (a[...,::16],a[...,6::16],a)],-1)
def restore(i,x,dist,f,act):
    y=x.copy();t=np.flatnonzero(dist)
    for r in range(x.shape[1]//16):
        e=(r+1)*16;d=dist[t]
        y[t,e-d+act[t,r,0]]=act[t,r,1]
        y[t+d+3,e%x.shape[1]]=f[t,r,6]*y[t,e-d+(x[t,e-2]<0)]
    return y
def simulate(i):
    k,n=cfg(i);raw,start=world(i)
    dist,f,var=plan(i,raw);ok=dist>0
    t=np.flatnonzero(ok);con=t+dist[t]+3
    points=np.concatenate([np.array([l,l+63,l+64,h-13]) for l,h in zip(np.r_[0,POINTS[:-1]],POINTS)])
    out={};u=uniforms(i)
    def add(key,a):out.setdefault(key,[]).append(a)
    probes=[common(i,j)[0] for j in range(6)]
    for m in range(6):
        rev=scramble(i,base,m) if m in (1,2) else np.zeros((T,n//16),'u1')
        x,p,s,act,snap=live(m,raw,start,dist,f,u,rev)
        if m==0:base=rev
        if m<5:
            np.testing.assert_array_equal(restore(i,raw,dist,f,act),x)
            add('action',act[ok])
            add('strength',np.max(abs(s[ok]),axis=2))
            add('rev',rev[ok])
        err=(p-x[1:])**2
        bad=(p>=0)!=(x[1:]>=0)
        err[CUT[1:]*B-1]=0;bad[CUT[1:]*B-1]=False
        add('loss',groups(err.reshape(NB,64,n).sum(1)))
        add('wrong',groups(bad.reshape(NB,64,n).sum(1)))
        for key,v in [('targetLoss',err),('targetWrong',bad)]:
            q=np.zeros(NB)
            np.add.at(q,t//64,v[con-1,::16].mean(1))
            add(key,q)
        add('snap',snap);add('t',points)
        for key,v in [('x',x),('p',p),('y',x[1:])]:add(key,v[points][:,[0,6,14]])
        del err,bad,p,x,s
        cdata=[]
        for j,hist in enumerate(probes):
            pred,a,c=probe(hist,snap[j])
            y=hist[65:];pred=pred[64:-1]
            cdata.append(dict(source=a,cue=c,listener=pred[:,::16],
                commonLoss=groups(((pred-y)**2).sum(0))/len(y),
                commonWrong=groups(((pred>=0)!=(y>=0)).sum(0))/len(y)))
        for key in cdata[0]:add(key,np.stack([z[key] for z in cdata]))
    return out
def job(i):
    start=time.monotonic()
    np.savez_compressed(path(i),**simulate(i))
    print(i,cfg(i),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
