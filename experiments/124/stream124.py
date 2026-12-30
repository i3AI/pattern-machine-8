from pathlib import Path
import numpy as np, sys, importlib.util
BASE=Path(__file__).resolve().parent
sys.path.insert(1,str(BASE.parent/'123'))
spec=importlib.util.spec_from_file_location('prior',BASE.parent/'123'/'run.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
import stream123
old=prior.old
align=old.align
cfg,layers,groups=prior.cfg,prior.layers,prior.groups
VISITS=prior.VISITS+['Reacquire','Vanish','Move','Halves','Diverge']
CONTROL=prior.CONTROL+tuple(range(18,23))
CHANGES=(19,20,22)
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([260000+k,n,key])
for module in (prior,stream123,stream123.source,old,align,old.express):module.rng=rng
def cut(i):
    t=prior.cut(i)
    return np.r_[t,t[-1]+np.cumsum([32768,49152,49152,32768,49152])]
def frames(i,j):
    if j<18:return prior.frames(i,j)
    if j<21:
        p,q=prior.frames(i,2 if j==20 else 0)
        return p[::-1],q*np.array([[-1],[1]])
    n=cfg(i)[1];z=rng(i,192).normal(size=(2,n//2,2))
    a=np.linalg.qr(z)[0]
    return tuple((a[:,:,k][:,None,:]*np.eye(2)[:,:,None]).reshape(2,n) for k in range(2))
def signs(i,j):
    if j not in CHANGES:return np.ones((32768,2))
    g=rng(i,100+j);a=g.choice([-1,1],2)
    s=np.vstack((a,np.where(g.random((49151,2))<1/192,-1,1))).cumprod(0)
    if j!=22:s[:,1]=s[:,0]
    return s
def world(i):
    n=cfg(i)[1];t=cut(i);x=np.empty((t[-1]+1,n))
    x[:t[18]]=prior.world(i)[:-1]
    for j in range(18,23):
        p,q=frames(i,j);seg=x[t[j]:t[j+1]]
        z=rng(i,j).normal(size=seg.shape)
        seg[:]=z
        seg[1:]+=(.8*signs(i,j)[:-1]*(z[:-1]@p.T)-.4*(z[1:]@q.T))@q
    x[-1]=x[-2]
    return x
