"""Unit with finite local history, no access to world, labels, clocks or other fits."""
import numpy as np
W=4096
H=12
def features(x):
    i,j=np.triu_indices(x.shape[1])
    return np.column_stack((x,x[:,i]*x[:,j]*np.where(i==j,1.,np.sqrt(2.))))
def quant(x):return np.rint((np.clip(x,-3.,3.)+3.)*10.5)/10.5-3.
def bias(x):return np.column_stack((x,np.ones(len(x))))
def ridge(x,y):
    return np.linalg.solve(x.T@x+len(x)*.001*np.eye(x.shape[1]),x.T@y)
def taps(z,i):
    return z[i[:,None]-np.arange(6)].reshape(len(i),-1)
def fit_f(y):
    mu=y.mean(0)
    a=y-mu
    lam,u=np.linalg.eigh(a.T@a/len(a))
    w=(u/np.sqrt(lam+.001))@u.T
    p=w@np.linalg.svd(w@(a[:-1].T@a[1:]/(len(a)-1))@w)[0][:,:2]
    return mu,p
def code(y,f):return (y-f[0])@f[1]
def score(y):
    cut=len(y)*3//4
    f=fit_f(y[:cut])
    z=quant(code(y,f))
    d=ridge(bias(z[:cut-1]),z[1:cut])
    b=z[cut:]
    return 1-np.mean((bias(b[:-1])@d-b[1:])**2)/max(1e-8,b[1:].var(0).mean())
def buffer(prev,new,n=W):
    if prev is None:return new[-n:].copy()
    return np.concatenate((prev,new))[-n:].copy()

class Unit:
    def __init__(self,arm):
        self.arm=arm
        self.x=self.ports=self.f=self.d=self.g=None
        self.pick=-1
        self.last=np.zeros((5,2))
        self.gains=[]
        self.n=0
        self.first=self.recent=None
    def data(self,x,ports):
        return np.column_stack((x,ports[:,self.pick] if self.pick>=0 else np.zeros_like(ports[:,0])))
    def emit(self,x,ports):
        # Every row depends only on current input and the previous five causal emissions.
        z=quant(code(features(self.data(x,ports)),self.f)) if self.f else np.zeros((len(x),2))
        seq=np.vstack([self.last,z])
        future=bias(taps(seq,np.arange(5,len(seq))))@self.d if self.d is not None else np.zeros_like(z)
        self.last=seq[-5:].copy()
        return z,future
    def update(self,x,ports,force=None):
        self.x=buffer(self.x,x)
        self.ports=buffer(self.ports,ports)
        self.n+=1
        off=score(features(np.column_stack((self.x,np.zeros_like(self.ports[:,0])))))
        self.gains=[]
        for p in self.ports.transpose(1,0,2):
            def quality(q):return score(features(np.column_stack((self.x,q))))
            cut=len(p)*3//4
            shifted=np.vstack([np.roll(z,len(z)//2,axis=0) for z in (p[:cut],p[cut:])])
            self.gains.append(quality(p)-max(off,quality(shifted)))
        self.pick=int(np.argmax(self.gains)) if max(self.gains)>=.02 else -1
        if force is not None:self.pick=int(force)
        if self.arm=='wire' and self.n>20:return
        y=features(self.data(self.x,self.ports))
        new=fit_f(y)
        # Compare codes in local input slots, even when a different wire now fills a slot.
        if self.arm!='naive':
            ref=self.f if self.arm in ('aligned','fixedlow','freeze') else self.recent
            if ref is not None:
                fresh=code(y,new)
                fresh-=fresh.mean(0)
                def match(reference):
                    old=code(y,reference)
                    old-=old.mean(0)
                    u,s,v=np.linalg.svd(fresh.T@old)
                    return s.sum()/max(1e-8,np.sqrt(np.sum(fresh**2)*np.sum(old**2))),u@v
                _,transform=match(ref)
                if self.arm in ('anchor','anchorfreeze','anchorlow','wire'):
                    confidence,first_transform=match(self.first)
                    if confidence>.85:transform=first_transform
                new=new[0],new[1]@transform
            if max(self.gains)>.10:
                if self.first is None:self.first=new
                self.recent=new
        self.f=new
        z=quant(code(y,self.f))
        i=np.arange(5,len(z)-H)
        self.d=ridge(bias(taps(z,i)),z[i+H])
        self.g=ridge(bias(z),y)
