from pathlib import Path
import sys,time,hashlib,ctypes as ct
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Orth','Linear','Fixed','Local','Rows','Parallel','Private','Bypass']
B=64
T=36864
NB=T//B
W=(2,8)
CUT=[0,128,192,320,384,512,576]
def world(k,o,null=False):
    with np.load(SOURCE) as src:
        raw=[np.unpackbits(src['text'][k]).reshape(-1,16)*2.-1,src['ink'][k].reshape(-1,16)/127.5-1]
    x=np.empty((T+1,16));ref=x.copy();lag=np.full(T,-1,'b')
    polarity=np.random.default_rng([89600+k,9]).choice([-1.,1.],2)
    for j in range(3):
        r=np.random.default_rng([89600+k,j])
        lo=j*12288
        v=r.choice([-1.,1.],(8200,16))
        t=np.arange(8192)+8
        far=np.where((v[t-4,12]>0)^(j==1),8,7)
        src=np.stack([v[t-far,16-far],v[t-2,4]],1)
        flips=np.where(r.random((8192,2))<.1,-1,1)
        if not null:v[9:,[0,6]]=(src*polarity*flips)[:-1]
        x[lo:lo+8192]=v[8:]
        ref[lo:lo+8192]=v[8:]
        ref[lo:lo+8192,[0,6]]=src
        lag[lo:lo+8192]=far
        a=4096*(j//2)
        x[lo+8192:lo+12288]=ref[lo+8192:lo+12288]=raw[(j+o)%2][a:a+4096]
    x[T]=ref[T]=x[-2]
    lag[np.array(CUT[1:])*B-1]=-2
    return x,ref,lag,polarity
def init(k,w,m):
    par=m==5
    q,r=np.linalg.qr(np.random.default_rng([89600+k,w,20+int(par)]).normal(size=(16,w,2,2) if par else (16,1,w+1,w+1)))
    return np.ascontiguousarray(q*np.sign(np.diagonal(r,axis1=-2,axis2=-1))[...,None,:])
def compute(k,w,m,inputs,debug=False,nb=NB):
    x,ref,lag,_=inputs
    loss=np.zeros((nb,16));stat=np.zeros((nb,16,4));eff=np.zeros((nb,3,6));ex=np.zeros((nb*B,3,2))
    full=None
    if m>=6:
        z=(x if m==6 else ref)
        a=np.full(16,.1);b=np.zeros(16)
        for j in range(nb):
            t=np.arange(j*B,j*B+B)
            pred=z[t]*a+b
            err=x[t+1]-pred
            stat[j,:,0]=a*a;stat[j,:,1]=b
            loss[j]=(err[lag[t]!=-2]**2).sum(0)
            ex[t,:,0]=pred[:,[0,6,5]];ex[t,:,1]=z[t][:,[0,6,5]]
            a+=.2*np.clip((err*z[t]).mean(0),-.5,.5)
            b+=.2*np.clip(err.mean(0),-.5,.5)
    else:
        q=init(k,w,m)
        if debug:full=np.empty((nb,16,q.shape[1],2*q.shape[-1]**2+2))
        fun=ct.CDLL(str(BASE/'scatter.so')).scatter
        fun.argtypes=[ct.c_int]*3+[ct.c_void_p]*8
        fun.restype=None
        args=(x,q,lag,loss,stat,eff,ex,full)
        assert all(v is None or v.flags.c_contiguous for v in args)
        fun(w,m,nb,*(None if v is None else v.ctypes.data for v in args))
    assert all(np.isfinite(v).all() for v in (loss,stat,eff,ex))
    return loss,stat,eff,ex,full
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as g:return dict(g)
def config(i):return i//4,i%2,W[(i//2)%2]
def samples(ex,x):
    t=[]
    for j,(l,r) in enumerate(zip(CUT,CUT[1:])):
        a,b=l*B,r*B-1
        err=(ex[:,a:b,0,0]-x[a+1:b+1,0])**2
        t+=list(a+np.array([0,8,63,127,2047,b-a-1,np.argmax(err[0]-err[7])]))
    return np.array(t)
def job(i):
    start=time.monotonic();k,o,w=config(i)
    inp=world(k,o);x,ref,lag,polarity=inp
    y=[compute(k,w,j,inp) for j in range(8)]
    loss,stat,eff,ex=[np.stack(a) for a in list(zip(*y))[:4]]
    t=samples(ex,x)
    null=world(k,o,True)
    nz=np.stack([compute(k,w,j,null)[0] for j in (0,6)])
    assert eff[[0,1,2,3,5],:,:,5].max()<1e-8
    np.savez_compressed(path(i),loss=loss.astype('f'),stat=stat.astype('f'),eff=eff[:6].astype('f'),
        null=nz.astype('f'),t=t,obs=x[t],y=x[t+1],ref=ref[t],sel=lag[t],polarity=polarity,examples=ex[:,t].astype('f'))
    print(i,k,o,w,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
