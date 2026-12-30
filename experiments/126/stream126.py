from pathlib import Path
import numpy as np, sys, importlib.util
BASE=Path(__file__).resolve().parent
sys.path.insert(1,str(BASE.parent/'123'))
spec=importlib.util.spec_from_file_location('prior',BASE.parent/'123'/'run.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
import stream123
old=prior.old
align=old.align
REF=BASE.parent/"125"
sys.path.insert(1,str(REF))
from source125 import ORIGINALS
import hashlib
layers,groups=prior.layers,prior.groups
VISITS=['Mix1','A','Mix2','B','Mix3','Return','Mix4']
DOMAINS=['Prose','Code','Ink']
WIDTHS=[16,32,128]
def cfg(i):return i//3,WIDTHS[i%3]
def rng(i,key):
    k,n=cfg(i);return np.random.default_rng([280000+k,n,key])
for module in (prior,stream123,stream123.source,old,align,old.express):
    module.cfg=cfg;module.rng=rng
def cut(i):return np.cumsum([0,2048,32768,2048,32768,2048,32768,2048])
def frames(i,j):
    assert j in (1,3,5)
    p,q=align.frames(i,j-1)
    return p[::-1],q*np.array([[-1],[1]])
def mixed(i):
    k,n=cfg(i);count=n//16
    with np.load(REF/'source.npz') as f:
        assert f['hashes'].tolist()==list(ORIGINALS.values())
        p,c=[np.unpackbits(f[name][k,:count],axis=1)*2.-1 for name in ('prose','code')]
        a=f['ink'][k,:2*count]/127.5-1
    blocks=[];groups=[]
    for g in range(count):
        pi=np.random.default_rng([125,k,100+g]).permutation(4)
        blocks.append(np.stack((p[g],c[g],a[2*g],a[2*g+1]))[pi])
        groups.extend(np.minimum(pi,2))
    layout=np.stack([np.random.default_rng([126,k,g]).permutation(4)+4*g for g in range(count)])
    shift=np.array([np.roll(layout,j,axis=1).ravel() for j in range(4)])
    a=np.concatenate(blocks).reshape(-1,8192,4)
    return np.vstack([a[p,j*2048:(j+1)*2048].transpose(1,0,2).reshape(-1,n) for j,p in enumerate(shift)]),np.array(groups)[shift]
def world(i):
    n=cfg(i)[1];t=cut(i);x=np.empty((t[-1]+1,n))
    samples,kind=mixed(i)
    for j in range(7):
        a=x[t[j]:t[j+1]]
        if j%2==0:
            a[:]=samples[1024*j:1024*j+2048]
        else:
            p,q=frames(i,j)
            z=rng(i,j-1).normal(size=(32770,n))[:,align.perm(i,j-1)]
            a[:]=z[2:]+(.8*(z[1:-1]@p.T)-.4*(z[2:]@q.T))@q
    x[-1]=x[-2]
    return x,kind
def schedule(i):
    n=cfg(i)[1];nb=cut(i)[-1]//32
    a=np.tile(np.arange(n//2-1,dtype=np.int32),(nb,1));sh=a.copy()
    gen=rng(i,183);other=rng(i,184)
    for b in range(nb):
        for s in groups(n):
            p=gen.permutation(s.stop-s.start)+s.start
            a[b,p]=p.reshape(-1,2)[:,::-1].ravel()
            sh[b,s]=other.permutation(len(p))+s.start
    return a,sh
