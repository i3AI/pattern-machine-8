from pathlib import Path
import sys, numpy as np, importlib.util
BASE=Path(__file__).resolve().parent
sys.path.insert(1,str(BASE.parent/'122'))
spec=importlib.util.spec_from_file_location('old',BASE.parent/'122'/'run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
import world as source
cfg,groups,layers=old.cfg,old.groups,old.layers
VISITS=old.VISITS+['Shared','Separate','Opposed']
CONTROL=old.CONTROL+(15,16,17)
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([250000+k,n,key])
source.rng=old.rng=old.align.rng=old.express.rng=rng
def cut(i):
    t=old.cut(i)
    return np.r_[t,t[-1]+49152*np.arange(1,4)]
frames=old.frames
def directions(i):
    p,q=frames(i,0)
    return p[::-1],q*np.array([[-1],[1]])
def signs(i,j):
    gen=rng(i,100+j)
    a=gen.choice([-1,1],2)
    seq=np.vstack((a,np.where(gen.random((49151,2))<1/192,-1,1))).cumprod(0)
    if j!=16:seq[:,1]=(1 if j==15 else -1)*seq[:,0]
    return seq
def world(i):
    n=cfg(i)[1];t=cut(i);x=np.empty((t[-1]+1,n))
    x[:t[15]]=old.world(i)[:-1]
    p,q=directions(i)
    for j in range(15,18):
        z=rng(i,j).normal(size=(49152,n))
        a=.5+.45*signs(i,j)[:-1]
        seg=x[t[j]:t[j+1]];seg[:]=z
        seg[1:]+=(a*(z[:-1]@p.T)+(np.sqrt(1-a*a)-1)*(z[1:]@q.T))@q
    x[-1]=x[-2]
    return x
