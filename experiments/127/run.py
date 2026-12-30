from pathlib import Path
import numpy as np,sys,time,ctypes as ct
BASE=Path(__file__).resolve().parent
sys.path.insert(1,str(BASE.parent/'125'))
import stream125 as src
from stream125 import old,align,WIDTHS,DOMAINS,cfg,cut
NAMES=['Cost','Random','Recent','Last','Bottom','Energy','Swapped','Empty','Global','Direct']
VISITS=['Mix1','Signal','Mix2','Reverse','Mix3','Return','Mix4']
MEASURES=['prior','remaining','left','bid error']
DIAG=['Cost','Uniform','Bottom','Swapped','Privileged']
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([290000+k,n,key])
for module in (src,src.prior,src.stream123,src.stream123.source,old,align,old.express):
    module.cfg=cfg;module.rng=rng
def world(i):
    n=cfg(i)[1];t=cut(i);x=np.empty((t[-1],n))
    a,kind=src.mixed(i)
    template=rng(i,380).choice([-1.,1.],size=n//2)
    for j in range(4):x[t[j*2]:t[j*2+1]]=a[j*2048:(j+1)*2048]
    for j in range(3):
        gen=rng(i,400+j);cue=gen.choice([-1.,1.],size=32769)
        signals=x[t[j*2+1]:t[j*2+2]]
        signals[:]=gen.choice([-1.,1.],size=signals.shape)
        v=np.empty((len(signals),n//2))
        v[:,:n//4]=cue[1:,None];v[:,n//4:]=cue[:-1,None]*(-1 if j==1 else 1)
        v*=template
        signals[:,::2]*=.55+.45*v;signals[:,1::2]*=.55-.45*v
    return x,kind,template,rng(i,343).random((len(x),n//2))
lib=ct.CDLL(str(BASE/'attend.so')).attend127
lib.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*16
lib.restype=ct.c_double
class Agent:
    def __init__(self,i,m):
        self.m=m;self.n=cfg(i)[1]
        self.trees=[old.Cascade(i) for _ in range(2)]
        self.state=np.zeros(4*self.n+1)
    def step(self,data,coin):
        n=self.n;r=n//2-2;args=[data,coin];moments=[]
        assert data.shape==(512,n) and coin.shape==(512,n//2)
        for tree in self.trees:
            M=np.zeros((2,r,2,4,8));moments.append(M)
            args.extend([tree.T,tree.W,tree.cv,tree.last,tree.prev,M])
        out=np.empty((512,9,n))
        args.extend([self.state,out])
        assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in args)
        err=lib(n,self.m,*(a.ctypes.data for a in args))
        assert 0<=err<1e-9
        for j,tr in enumerate(self.trees):
            if not j or self.m in (0,4,5,6,7,9):
                tr.T=align.update(tr.T,tr.cov,moments[j]/256,0,None)
        return out
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def simulate(i):
    x,kind,template,coin=world(i);n=len(x[0]);t=cut(i);nb=len(x)//32
    ticks=np.array([l+v for l,h in zip(t,t[1:]) for v in (0,31,32,(h-l)//2,h-l-1)])
    records=np.empty((10,len(ticks),9,n))
    # Region 0/1/2 for prose, code, ink. On synthetic visits use 0/1 for cue and response.
    totals=np.zeros((10,nb,3,4));diagnostic=np.zeros((nb,3,5))
    count=np.zeros((nb,3),int);raw=np.repeat(kind,2)
    syn=np.arange(n//2)//(n//4)
    for m in range(10):
        c=Agent(i,m)
        for l in range(0,len(x),512):
            sl=slice(l//32,l//32+16);data=x[l:l+512];r=c.step(data,coin[l:l+512])
            ids=np.flatnonzero((ticks>=l)&(ticks<l+512));records[m,ids]=r[ticks[ids]-l]
            u,z,p,bid,mask,low,*_=r.transpose(1,0,2)
            e=(data-p)**2;hidden=1-mask
            cost=(e*.25-bid)**2
            def paired(a):return a[:,::2]+a[:,1::2]
            res=np.stack([paired(e),paired(e*hidden),mask[:,::2],paired(cost)],2)
            if not m:
                def choice(q):return np.sign(q[:,::2]-q[:,1::2])
                preference=np.stack([choice(bid),np.zeros_like(mask[:,::2]),choice(low),-choice(bid),choice(e)],2)
                alt=.5*paired(e)[:,:,None]-.25*preference*(e[:,::2]-e[:,1::2])[:,:,None]
            kinds=syn if np.searchsorted(t[1:],l,side='right')%2 else raw
            for j in range(kinds.max()+1):
                keep=kinds==j
                totals[m,sl,j]=res[:,keep].reshape(16,-1,4).sum(1)
                if not m:
                    count[sl,j]=keep.sum()*32
                    diagnostic[sl,j]=alt[:,keep].reshape(16,-1,5).sum(1)
    return dict(time=ticks,target=x[ticks],coin=coin[ticks],kind=kind,template=template,
                samples=records,totals=totals,diagnostic=diagnostic,count=count)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
