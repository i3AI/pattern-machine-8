"""The full 121 stream followed by two simultaneous local and remote laws."""
from pathlib import Path
import numpy as np,sys,importlib.util
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('express',BASE.parent/'121'/'run.py')
express=importlib.util.module_from_spec(spec);spec.loader.exec_module(express)
align=express.align
cfg,groups=express.cfg,express.groups
VISITS=express.VISITS+['Both','Reverse']
CONTROL=express.CONTROL+(13,14)
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([240000+k,n,key])
express.rng=align.rng=rng
def cut(i):
    t=express.cut(i)
    return np.r_[t,t[-1]+np.array([32768,65536])]
def frames(i,j):return align.frames(i,j if j<13 else 0)
def dynamics(i,j):
    assert j in (13,14)
    n=cfg(i)[1];P,Q=frames(i,j)
    D=np.outer(Q[1],P[0])-np.outer(Q[0],P[1])
    H=.5*np.eye(n)+(.6 if j==13 else -.6)*D
    return H,np.linalg.cholesky(np.eye(n)-H@H.T)
def world(i):
    n=cfg(i)[1];t=cut(i);x=np.empty((t[-1]+1,n))
    x[:t[13]]=express.world(i)[:-1]
    for j in (13,14):
        H,L=dynamics(i,j)
        a=x[t[j]:t[j+1]]
        z=rng(i,j).normal(size=a.shape)
        a[0]=z[0];a[1:]=z[1:]@L.T
        for k in range(1,len(a)):a[k]+=H@a[k-1]
    x[-1]=x[-2]
    return x
