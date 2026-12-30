from pathlib import Path
import sys,time,hashlib,ctypes as ct
import numpy as np
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'089'/'source.npz'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='ead6d0c76ac6815c0d2c4dd1db5dff08d0d6be497f703736985371c16f04532f'
NAMES=['Exchange','Slope','Own','Correlation','Random','Locked','Fixed','Ring','Given','Cut','Private']
B=64
def cfg(i):return i//2,(16,48)[i%2]
def cuts(n):
    a=32*(n//2-1)
    return np.cumsum([0,a,32,a,32,a])
def world(i):
    k,n=cfg(i);K=n//2;edges=cuts(n);nb=int(edges[-1]);T=nb*B
    rng=lambda j:np.random.default_rng([92000+k,n,j])
    pol=rng(20).choice([-1.,1.],n//4)
    cycle=rng(23).permutation(np.delete(np.arange(n//4),1))
    p=np.arange(n//4);p[cycle]=np.roll(cycle,-1)
    x=np.empty((T+1,n));given=np.empty((nb,K),'i')
    with np.load(SOURCE) as f:
        raw=[np.unpackbits(f['text'][k])*2.-1,f['ink'][k].flatten()/127.5-1]
    for j,(l,h) in enumerate(zip(edges,edges[1:])):
        t=(h-l)*64
        if j%2:
            x[64*l:64*h]=raw[j//2][:n*t].reshape(t,n)
            given[l:h]=given[l-1];continue
        q=p if j!=2 else np.argsort(p)
        g=rng(j)
        v=g.choice([-1.,1.],(t+3,n))
        flip=np.where(g.random((t,n//4))<.1,-1,1)
        v[3:,2::4]=v[:-3,4*q]*pol*flip
        x[64*l:64*h]=v[3:]
        given[l:h,::2]=2*q+1;given[l:h,1::2]=np.arange(2,K+1,2)
    x[-1]=x[-2]
    def qr(j):
        q,r=np.linalg.qr(rng(j).normal(size=(n,9,9)))
        return q*np.sign(np.diagonal(r,axis1=-2,axis2=-1))[...,None,:]
    u=qr(22);initial=np.stack([u,qr(21)@u.swapaxes(1,2)],axis=1)
    def plan(j,m):
        return rng(j).permuted(np.tile(np.arange(m,dtype='i'),(nb,1)),axis=1)
    return x,initial,plan(25,K),given,plan(26,K//2),rng(24).permutation(K).astype('i')+1
def compute(i,inp,m,actual=None,debug=False,nb=None):
    _,n=cfg(i);K=n//2;edges=cuts(n)
    if nb is None:nb=int(edges[-1])
    x,initial,schedule,given,random,first=inp
    ports=np.zeros((nb,K),'i');ports[0]=first
    action=np.zeros_like(ports) if m!=4 else actual[:nb].copy()
    stats=np.zeros((nb,5));pred=np.empty((nb*B,n))
    muted=np.zeros((nb,n));prev=np.zeros_like(muted)
    log=np.empty((nb,n,173)) if debug else None
    trace=np.empty((nb,64,K,4)) if debug else None
    if m==10:
        a=np.full(n,.1);b=np.zeros(n)
        for j in range(nb):
            t=j*64+np.arange(64);v=x[t]
            pred[t]=a*v+b;e=x[t+1]-pred[t]
            a+=.2*np.clip((e*v).mean(0),-.5,.5);b+=.2*np.clip(e.mean(0),-.5,.5)
    else:
        f=ct.CDLL(str(BASE/'contact.so')).contact
        args=(x,initial,schedule,given,random,ports,action,stats,pred,muted,prev,log,trace)
        assert all(a is None or a.flags.c_contiguous for a in args)
        f.argtypes=[ct.c_int]*4+[ct.c_void_p]*len(args);f.restype=None
        f(n,nb,m,int(edges[1]),*(a.ctypes.data if a is not None else None for a in args))
    assert np.isfinite(pred).all()
    return pred,ports,action,stats,muted,prev,log,trace
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as a:return dict(a)
def job(i):
    start=time.monotonic();_,n=cfg(i);edges=cuts(n);nb=int(edges[-1])
    inp=world(i);x=inp[0]
    rec=[compute(i,inp,0)]
    for m in range(1,11):rec.append(compute(i,inp,m,rec[0][2]))
    pred=np.stack([u[0] for u in rec])
    loss=(pred-x[1:])**2
    wrong=(pred>=0)!=(x[1:]>=0)
    # Preserve crossing losses so diagnostic replays can include the full block.
    last=edges[1:]*64-1
    t=[]
    for l,h in zip(edges,edges[1:]):
        a,b=l*64,h*64-1
        diff=loss[0,a:b,2]-loss[6,a:b,2]
        t.extend([a,a+63,a+64,a+511,b-1,a+diff.argmax(),a+diff.argmin()])
    sites=[2,1,6]
    np.savez_compressed(path(i),loss=loss.reshape(11,nb,64,n).sum(2),cross=loss[:,last],
        wrong=wrong.reshape(11,nb,64,n).sum(2).astype('u1'),miss=wrong[:,last],
        ports=np.stack([u[1] for u in rec[:10]]).astype('b'),action=np.stack([u[2] for u in rec[:4]]).astype('b'),
        stats=np.stack([u[3] for u in rec[:6]]),muted=rec[0][4],prev=rec[0][5],
        t=t,x=x[t][:,sites],y=x[np.array(t)+1][:,sites],p=pred[:,t][:,:,sites])
    print(i,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
