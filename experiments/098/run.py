from pathlib import Path
import sys,time,hashlib,ctypes as ct
import numpy as np
BASE=Path(__file__).resolve().parent
NAMES=['Full','Slope','Scalar','Own','Shift','Adapt','Joint','Private']
B=64
CUT=np.array([0,192,384,576,608,640])
NB=int(CUT[-1]);T=NB*B
SITES=[0,6,5]
A,E=CUT[3:5]*64
def order(o):
    return ['10','01','00','11','10'] if o==0 else ['01','10','00','11','01']
def world(k,o):
    x=np.empty((T+1,16))
    inp=np.empty((T,5))
    polarity=np.random.default_rng([89800+k,20]).choice([-1.,1.],2)
    for j,(name,l,h) in enumerate(zip(order(o),CUT,CUT[1:])):
        n=(h-l)*B
        r=np.random.default_rng([89800+k,j])
        v=r.choice([-1.,1.],(n+8,16))
        t=np.arange(n)+8
        u=inp[l*B:h*B]=np.stack([v[t-(16-i),i] for i in [8,9,13,11,14]],1)
        xx,yy,zz,aa,bb=u.T
        inner=np.where((aa>0)^int(name[0]),xx,yy)
        far=np.where((bb>0)^int(name[1]),inner,zz)
        src=np.stack([far,v[t-2,4]],1)
        flips=np.where(r.random((n,2))<.1,-1,1)
        v[9:,[0,6]]=(src*polarity*flips)[:-1]
        x[l*B:h*B]=v[8:]
    x[-1]=x[-2]
    return x,inp,polarity
def init(k):
    q,r=np.linalg.qr(np.random.default_rng([89800+k,21]).normal(size=(16,9,9)))
    return np.ascontiguousarray(q*np.sign(np.diagonal(r,axis1=-2,axis2=-1))[...,None,:])
def compute(k,x,m,debug=False,n=NB):
    pred=np.zeros((n*B,3));loss=np.zeros((n,16));pick=np.zeros((n,16,2));stats=np.zeros((n,8))
    log=None
    if m==7:
        a=np.full(16,.1);b=np.zeros(16);pick[:,:,0]=-1
        for j in range(n):
            u=x[B*j:B*(j+1)]
            p=a*u+b;d=x[B*j+1:B*(j+1)+1]-p
            pred[B*j:B*(j+1)]=p[:,SITES]
            loss[j]=(d**2).sum(0)
            a+=.2*np.clip((d*u).mean(0),-.5,.5)
            b+=.2*np.clip(d.mean(0),-.5,.5)
    else:
        if debug:log=np.zeros((n,16,173))
        q=init(k)
        f=ct.CDLL(str(BASE/'history.so')).history
        f.argtypes=[ct.c_int]*3+[ct.c_void_p]*7;f.restype=None
        assert x.flags.c_contiguous and x.dtype==float and x.shape[0]>=n*B+1
        args=(x,q,loss,pred,pick,stats,log)
        f(m,n,(17*k+11)%79,*(a.ctypes.data if a is not None else None for a in args))
    assert all(np.isfinite(a).all() for a in (pred,loss,pick,stats))
    # Loss at all sites includes crossing targets. Remove those for valid forecast scores below.
    return pred,loss,pick,stats,log
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as g:return dict(g)
def job(i):
    start=time.monotonic();k,o=divmod(i,2)
    x,inp,pol=world(k,o)
    y=[compute(k,x,m,debug=(m<7)) for m in range(8)]
    pred,loss,pick,stats=[np.stack(z) for z in list(zip(*y))[:4]]
    # Recompute final output of each visit for non-sampled sites by replaying only its final block.
    last=CUT[1:]-1
    for m in range(7):
        u=y[m][4][last]
        q=u[:,:,:162].reshape(len(last),16,2,9,9)
        h=u[:,:,164:].copy()
        for t in range(B):
            z=np.roll(h,1,axis=1)
            z[:,:,0]=x[last*B+t]
            h=np.einsum('...ij,...j->...i',q[np.arange(len(last))[:,None],np.arange(16),(z[:,:,0]>=0).astype(int)],z)
        p=h[:,:,0]*u[:,:,162]+u[:,:,163]
        np.testing.assert_allclose(p[:,SITES],pred[m,last*B+63],atol=1e-9,rtol=0)
        loss[m,last]-=(p-x[(last+1)*B])**2
    a=np.full(16,.1);b=np.zeros(16)
    for j in range(NB):
        u=x[B*j:B*(j+1)];d=x[B*j+1:B*(j+1)+1]-a*u-b
        if j in last:loss[7,j]-=d[-1]**2
        a+=.2*np.clip((d*u).mean(0),-.5,.5);b+=.2*np.clip(d.mean(0),-.5,.5)
    log=y[0][4]
    dates=list(range((17*k+11)%79,576,79))[-8:]
    dates=sorted(dates,key=lambda d:((d-(17*k+11)%79)//79)%8)+[576]
    err=(pred-x[1:,SITES])**2
    t=[]
    for l,h in zip(CUT,CUT[1:]):
        a,b=l*B,h*B-1
        d=err[0,a:b,0]-err[5,a:b,0]
        t.extend([a,a+63,a+64,a+127,a+511,b-1,a+d.argmax(),a+d.argmin()])
    np.savez_compressed(path(i),loss=loss,pick=pick[:7],t=t,x=x[t][:,SITES],y=x[np.array(t)+1][:,SITES],p=pred[:,t],
        far=pred[:,A:E,0],dates=dates,bank=log[dates,:,:164],h=log[576,:,164:],inp=inp[A:E],pol=pol)
    print(i,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):job(i)
