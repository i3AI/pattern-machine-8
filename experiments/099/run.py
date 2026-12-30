from pathlib import Path
import sys,time,hashlib,ctypes as ct
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Probe','Scalar','Adapt','Linear','Local','Fixed','Travel','Full','Private','Bank']
FLIP=[0,1,2,6];SELECT=[0,1,6]
B=64
CUT=np.array([0,192,256,448,512,704])
NB=704;T=NB*B;SITES=[0,6,5]
OBS=np.arange(20,63,6)
ACTIVE=np.arange(NB)%256<192
def config(i):return i//4,i%2,[4,8][i//2%2]
def delay(o,j):return 2+4*(o^(j==2))
def world(k,o,d):
    x=np.empty((T+1,16));bank=np.empty((T,10))
    with np.load(SOURCE) as f:
        raw=[np.unpackbits(f['text'][k]).reshape(-1,16)*2.-1,f['ink'][k].reshape(-1,16)/127.5-1]
    polarity=np.random.default_rng([89900+k,20]).choice([-1.,1.],2)
    for j,(l,h) in enumerate(zip(CUT,CUT[1:])):
        n=(h-l)*B
        if j%2:
            x[l*B:h*B]=raw[o^(j//2)][:n]
            v=x[l*B-20:h*B]
        else:
            r=np.random.default_rng([89900+k,j])
            v=r.choice([-1.,1.],(n+20,16))
        t=np.arange(n)+20
        lag=np.where(v[t-2,14]>0,d,d-1)
        m=bank[l*B:h*B]=v[(t-lag)[:,None]-np.arange(10),(16-lag)[:,None]]
        if j%2==0:
            src=np.stack([m[:,delay(o,j)],v[t-2,4]],1)
            flips=np.where(r.random((n,2))<.1,-1,1)
            v[21:,[0,6]]=(src*polarity*flips)[:-1]
            x[l*B:h*B]=v[20:]
    x[-1]=x[-2]
    eps=np.random.default_rng([89900+k,22]).choice([-1.,1.],(T,16))
    return x,bank,eps
def init(k):
    q,r=np.linalg.qr(np.random.default_rng([89900+k,21]).normal(size=(16,9,9)))
    return np.ascontiguousarray(q*np.sign(np.diagonal(r,axis1=-2,axis2=-1))[...,None,:])
def compute(k,d,inp,m,debug=False,n=NB):
    x,bank,eps=inp
    pred=np.zeros((n*B,16));dp=np.zeros((n,8,2,10));pick=np.zeros((n,16,2));pick[:,:,0]=-1
    stats=np.zeros((n,4))
    log=np.zeros((n,16,173)) if debug or m==7 else None
    if m>=8:
        a=np.full(16,.1);b=np.zeros(16);w=np.zeros(10);bias=0
        for j in range(n):
            t=np.arange(j*B,j*B+B);u=x[t]
            p=a*u+b;err=x[t+1]-p
            a+=.2*np.clip((err*u).mean(0),-.5,.5);b+=.2*np.clip(err.mean(0),-.5,.5)
            if m==9:
                f=bank[t];p[:,0]=f@w+bias;e=x[t+1,0]-p[:,0]
                w+=.2*np.clip(f.T@e/B,-.5,.5);bias+=.2*np.clip(e.mean(),-.5,.5)
            pred[t]=p
    else:
        q=init(k)
        lib=ct.CDLL(str(BASE/'wait.so'))
        phase=(17*k+11)%79
        if m<7:
            f=lib.wait_unit;ints=(m,n,phase,d)
            args=(x,q,eps,ACTIVE.astype('b'),pred,dp,pick,stats,log)
        else:
            f=lib.history;ints=(0,n,phase)
            loss=np.zeros((n,16));sample=np.zeros((n*B,3));s=np.zeros((n,8))
            args=(x,q,loss,sample,pick,s,log)
        f.argtypes=[ct.c_int]*len(ints)+[ct.c_void_p]*len(args);f.restype=None
        assert all(v is None or v.flags.c_contiguous for v in args)
        f(*ints,*(v.ctypes.data if v is not None else None for v in args))
        if m==7:
            # Original kernel logs three sites. Reconstruct every prediction from saved block starts.
            q=log[:,:,:162].reshape(n,16,2,9,9);h=log[:,:,164:].copy()
            for j in range(B):
                u=np.roll(h,1,1);u[:,:,0]=x[j:n*B:B]
                h=np.einsum('bsij,bsj->bsi',q[np.arange(n)[:,None],np.arange(16),(u[:,:,0]>=0).astype(int)],u)
                pred[j::B]=h[:,:,0]*log[:,:,162]+log[:,:,163]
            np.testing.assert_allclose(sample,pred[:,SITES],rtol=0,atol=1e-9)
            np.testing.assert_allclose(loss,((pred-x[1:n*B+1])**2).reshape(n,64,16).sum(1),rtol=0,atol=1e-8)
    assert all(np.isfinite(a).all() for a in [pred,dp,pick,stats])
    return pred,dp,pick,stats,log
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as g:return dict(g)
def job(i):
    start=time.monotonic();k,o,d=config(i)
    inp=world(k,o,d);x,bank,_=inp
    y=[compute(k,d,inp,m)[:4] for m in range(10)]
    pred=np.stack([a[0] for a in y])
    err=pred-x[1:]
    loss=err**2
    wrong=(pred[:,:,[0,6]]>=0)!=(x[1:,[0,6]]>=0)
    loss[:,CUT[1:]*B-1]=0;wrong[:,CUT[1:]*B-1]=False
    t=[]
    for l,h in zip(CUT,CUT[1:]):
        a,b=l*B,h*B-1
        diff=loss[0,a:b,0]-loss[6,a:b,0]
        t.extend([a,a+63,a+64,a+127,a+511,b-1,a+diff.argmax(),a+diff.argmin()])
    dp=np.stack([y[m][1] for m in FLIP])
    sampled=np.arange(NB)[:,None]*64+OBS
    delta=dp*(dp+2*err[FLIP][:,sampled,0,None,None])
    np.savez_compressed(path(i),loss=loss.reshape(10,NB,B,16).sum(2),wrong=wrong.reshape(10,NB,B,2).sum(2).astype('u1'),
        flip=np.stack([np.mean(dp**2,2),delta.mean(2)],-1).astype('f'),
        pick=np.stack([y[m][2] for m in SELECT]),stats=np.stack([y[m][3] for m in SELECT]),
        t=t,x=x[t][:,SITES],y=x[np.array(t)+1][:,SITES],p=pred[:,t][:,:,SITES],inputs=bank[t])
    print(i,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
