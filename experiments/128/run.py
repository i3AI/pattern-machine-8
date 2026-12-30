from pathlib import Path
import numpy as np,sys,time,ctypes as ct,importlib.util
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('attend',BASE.parent/'127'/'run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
old,align,src,cfg,WIDTHS,DOMAINS=prev.old,prev.align,prev.src,prev.cfg,prev.WIDTHS,prev.DOMAINS
NAMES=['Outside','Random','Strength','Slope','All','Inside','Wrong','Surprise','Cost','Direct','Wire']
VISITS=['Mix1','Need','Mix2','Switch','Mix3','Return','Mix4','Risk']
FIELDS=['input','prediction','bid','seen','raw','slope','strength','inside','innovation','pending']
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([300000+k,n,key])
for module in (prev,src,src.prior,src.stream123,src.stream123.source,old,align,old.express):
    module.cfg=cfg;module.rng=rng
def cut(i):return np.cumsum([0]+[2048,32768]*4)
def world(i):
    n=cfg(i)[1];t=cut(i);x=np.empty((t[-1],n))
    a,kind=src.mixed(i);wire=np.zeros((8,n))
    gen=rng(i,501);side=gen.integers(2,size=(n//8,2))
    signs=gen.choice([-1.,1.],size=(n//8,4))
    for j in range(4):x[t[j*2]:t[j*2+1]]=a[j*2048:(j+1)*2048]
    for j in range(3):
        z=rng(i,510+j).choice([-1.,1.],size=(32769,n))
        dest=x[t[2*j+1]:t[2*j+2]].reshape(-1,n//8,8)
        dest[:,:,:4]=z[1:].reshape(-1,n//8,8)[:,:,:4]
        pos=np.arange(n//8)[:,None]*8+np.array([0,2])+(side^(j==1))
        dest.reshape(-1,n)[:,pos[:,0]]*=.6
        dest[:,:,4:]=np.repeat(z[:-1,pos],2,axis=2)*signs*(1-2*(j==1))
        wire[2*j+1,pos]=1.
    template=rng(i,380).choice([-1.,1.],size=n//2)
    gen=rng(i,400);cue=gen.choice([-1.,1.],size=32769)
    signals=x[t[7]:];signals[:]=gen.choice([-1.,1.],size=signals.shape)
    v=np.empty((len(signals),n//2))
    v[:,:n//4]=cue[1:,None];v[:,n//4:]=cue[:-1,None];v*=template
    signals[:,::2]*=.55+.45*v;signals[:,1::2]*=.55-.45*v
    return x,kind,wire,signs,rng(i,343).random((len(x),n//2))
lib=ct.CDLL(str(BASE/'benefit.so')).benefit128
lib.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*12
lib.restype=ct.c_double
class Agent:
    def __init__(self,i,m):
        self.m=m;self.n=cfg(i)[1]
        if m in (8,9):self.full=prev.Agent(i,0 if m==8 else 9)
        else:
            self.tree=old.Cascade(i)
            self.state=np.zeros(4*self.n)
    def step(self,data,coin,wire,debug=False):
        n=self.n;r=n//2-2
        if self.m in (8,9):
            a=self.full.step(data,coin);out=np.zeros((512,10,n))
            out[:,:5]=a[:,[0,2,3,4,6]]
            return out
        tr=self.tree;M=np.zeros((2,r,2,4,8));out=np.empty((512,10,n))
        self.blocks=np.empty((16,r+1,3,4,4)) if debug else None
        args=[data,coin,tr.T,tr.W,tr.cv,tr.last,tr.prev,M,self.state,out,wire,self.blocks]
        assert data.shape==(512,n) and coin.shape==(512,n//2) and wire.shape==(n,)
        assert all(a is None or a.dtype==np.float64 and a.flags.c_contiguous for a in args)
        err=lib(n,self.m,*(a.ctypes.data if a is not None else None for a in args))
        assert 0<=err<1e-9
        tr.T=align.update(tr.T,tr.cov,M/256,0,None)
        return out
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def load(i):
    with np.load(path(i)) as f:return dict(f)
def regions(j,n,kind):
    if j==7:return np.arange(n//2)//(n//4)
    if j%2:return np.arange(n//2)%4
    return np.repeat(kind,2)
def simulate(i):
    x,kind,wire,signs,coin=world(i);n=len(x[0]);t=cut(i);nb=len(x)//32
    ticks=np.array([l+v for l,h in zip(t,t[1:]) for v in (0,31,32,(h-l)//2,h-l-1)])
    records=np.empty((11,len(ticks),10,n))
    totals=np.zeros((11,nb,4,4));credit=np.zeros((nb,4,2,5))
    count=np.zeros((nb,4),int)
    for m in range(11):
        c=Agent(i,m)
        for l in range(0,len(x),512):
            sl=slice(l//32,l//32+16);j=np.searchsorted(t[1:],l,side='right')
            data=x[l:l+512];r=c.step(data,coin[l:l+512],wire[j])
            ids=np.flatnonzero((ticks>=l)&(ticks<l+512));records[m,ids]=r[ticks[ids]-l]
            u,p,bid,mask,raw,slope,q,inside,d,pending=r.transpose(1,0,2)
            e=(data-p)**2
            def paired(a):return a[:,::2]+a[:,1::2]
            res=np.stack([paired(e),paired(e*(1-mask)),mask[:,::2],paired(mask*wire[j])],2)
            kinds=regions(j,n,kind)
            if not m:
                a=np.stack([slope,q,inside,d*d,pending],2).reshape(512,n//2,2,5)
            for b in range(kinds.max()+1):
                keep=kinds==b
                totals[m,sl,b]=res[:,keep].reshape(16,-1,4).sum(1)
                if not m:
                    count[sl,b]=keep.sum()*32
                    credit[sl,b]=a[:,keep].reshape(16,-1,2,5).sum(1)
    return dict(time=ticks,target=x[ticks],coin=coin[ticks],kind=kind,wire=wire,signs=signs,
                samples=records,totals=totals,credit=credit,count=count)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        t=time.monotonic();a=simulate(i)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(path(i),**a)
        print(i,cfg(i),round(time.monotonic()-t,2),flush=True)
