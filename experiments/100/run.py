from pathlib import Path
import sys,time,hashlib,ctypes as ct
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Fold','Identity','ReLU','Stop','Cut','Fixed','Gate','Linear','Private']
B=64
CUT=np.array([0,768,832,1600,1664,2432])
NB=int(CUT[-1]);T=NB*B;SITES=[0,6,5]
def config(i):return i//4,i%2,[4,8][i//2%2]
def sim(o,j):return bool(o^(j==2))
def world(k,o,d):
    x=np.empty((T+1,16))
    with np.load(SOURCE) as f:
        raw=[np.unpackbits(f['text'][k]).reshape(-1,16)*2.-1,f['ink'][k].reshape(-1,16)/127.5-1]
    polarity=np.random.default_rng([91000+k,20]).choice([-1.,1.],2)
    for j,(l,h) in enumerate(zip(CUT,CUT[1:])):
        n=(h-l)*B
        if j%2:
            x[l*B:h*B]=raw[o^(j//2)][:n]
            continue
        r=np.random.default_rng([91000+k,j])
        v=r.choice([-1.,1.],(n+20,16))
        t=np.arange(n)+20
        a=v[t-d-2,16-d]
        b=v[t-d-1-int(sim(o,j)),17-d]
        c=v[t-(d+2 if sim(o,j) else 2),14]
        src=np.stack([np.where(c>0,a,b),v[t-2,4]],1)
        flips=np.where(r.random((n,2))<.1,-1,1)
        v[21:,[0,6]]=(src*polarity*flips)[:-1]
        x[l*B:h*B]=v[20:]
    x[-1]=x[-2]
    return x,polarity
def init(k,m):
    def qr(j):
        q,r=np.linalg.qr(np.random.default_rng([91000+k,j]).normal(size=(16,9,9)))
        return q*np.sign(np.diagonal(r,axis1=-2,axis2=-1))[...,None,:]
    q=qr(21);u=qr(22)
    return np.stack([u,q@u.swapaxes(1,2)] if m<6 else [q,q],axis=1)
def times(o):
    return np.array([b*64+t for j in (0,2,4) if sim(o,j)
        for z in (160,736) for b in range(CUT[j]+z,CUT[j]+z+32) for t in (16,32,48,62)])
def compute(k,o,d,x,m,debug=False,n=NB):
    t=times(o);t=t[t<n*B]
    p=np.empty((n*B,16));table=np.empty((len(t),8));ledger=np.zeros((len(t),3,4))
    log=np.empty((n,16,173)) if debug else None
    if m==8:
        a=np.full(16,.1);b=np.zeros(16)
        for j in range(n):
            ids=np.arange(j*B,j*B+B);u=x[ids]
            p[ids]=a*u+b;err=x[ids+1]-p[ids]
            a+=.2*np.clip((err*u).mean(0),-.5,.5);b+=.2*np.clip(err.mean(0),-.5,.5)
        table[:]=p[t,0,None]
    else:
        sample=np.full(n*B,-1,np.int32);sample[t-d-2]=np.arange(len(t))
        f=ct.CDLL(str(BASE/'fold.so')).unit100
        args=x,init(k,m),sample,p,table,ledger,log
        assert all(v is None or v.flags.c_contiguous for v in args)
        f.argtypes=[ct.c_int]*3+[ct.c_void_p]*len(args);f.restype=None
        f(m,n,d,*(v.ctypes.data if v is not None else None for v in args))
    assert np.isfinite(p).all() and np.isfinite(table).all()
    actual=(x[(t-d-2)[:,None],[16-d,17-d,14]]>0)@[4,2,1]
    np.testing.assert_allclose(table[np.arange(len(t)),actual],p[t,0],atol=1e-12,rtol=0)
    if m==0:np.testing.assert_allclose(ledger[:,:,:3].sum(2),1,atol=1e-10,rtol=0)
    return p,table,ledger,log
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as g:return dict(g)
def job(i):
    start=time.monotonic();k,o,d=config(i)
    x,pol=world(k,o,d)
    r=[compute(k,o,d,x,m) for m in range(len(NAMES))]
    pred=np.stack([z[0] for z in r]);loss=(pred-x[1:])**2
    wrong=(pred[:,:,[0,6]]>=0)!=(x[1:,[0,6]]>=0)
    loss[:,CUT[1:]*B-1]=0;wrong[:,CUT[1:]*B-1]=False
    t=[]
    for l,h in zip(CUT,CUT[1:]):
        a,b=l*B,h*B-1
        diff=loss[0,a:b,0]-loss[6,a:b,0]
        t.extend([a,a+63,a+64,a+127,a+511,b-1,a+diff.argmax(),a+diff.argmin()])
    u=times(o);source=x[(u-d-2)[:,None],[16-d,17-d,14]]
    np.savez_compressed(path(i),loss=loss.reshape(9,NB,B,16).sum(2),wrong=wrong.reshape(9,NB,B,2).sum(2).astype('u1'),
        t=t,x=x[t][:,SITES],y=x[np.array(t)+1][:,SITES],p=pred[:,t][:,:,SITES],
        pol=pol,u=u,source=source,observed=x[u+1,0],local=x[u,0],table=np.stack([z[1] for z in r]),ledger=r[0][2])
    print(i,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
