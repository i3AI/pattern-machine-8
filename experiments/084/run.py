from pathlib import Path
import importlib,sys,hashlib,json
import numpy as np
from pm8.sensing import simulate,NAMES,B
old=importlib.import_module('experiments.078.run')
BASE=Path(__file__).resolve().parent
N=old.N;T=old.T;SEEDS=range(88400,88412)
def job(i):return SEEDS[i%12],[8,32][i//24],i//12%2
def path(s,k,d):return BASE/'runs'/f'{s}-{k}-{d}.npz'
def read(*args):
    with np.load(path(*args)) as r:return dict(r)
def digest(*xs):
    h=hashlib.sha256()
    for x in xs:h.update(x.tobytes())
    return np.frombuffer(h.digest(),np.uint8)
def sensing(s,k,a,r):
    rng=np.random.default_rng([s,k,84])
    def lookup(n,idx):
        j=rng.integers(4,size=n);b=rng.choice([-1,1],size=n)
        return (.95*b[:,None]*np.eye(4)[j])[idx]
    truth=np.stack([lookup(k*3//4,r['family']),lookup(len(a['end']),r['obj'])])
    z=rng.normal(size=(N,8));noise=rng.normal(size=(N,4,8))
    explore=rng.random(N)<.25;draw=rng.integers(4,size=N)
    reading=truth[...,None]*z[:,None]+np.sqrt(1-truth[...,None]**2)*noise
    payoff=r['pay'][0]+(z[:,None]*a['opts']).sum(-1)
    return truth,reading,payoff,explore,draw
def run(s,k,d):
    a,q,r=old.prepare(s,k,d)
    truth,x,y,e,j=sensing(s,k,a,r)
    r.update(truth=truth,explore=e,draw=j,reward=y,input_sha=digest(x,q,a['opts'],a['cue']))
    for label in ('truth','draw','family','labels','obj','cur','visit'):
        if label!='truth':r[label]=r[label].astype('i2')
    seq=[simulate(q,a['cue'],r['mem'],r['sim'],a['opts'],y,x[l],truth[l],e,j) for l in range(2)]
    for key in seq[0]:
        v=np.stack([z[key] for z in seq]);assert np.isfinite(v).all()
        if key=='weights':r['fit_sha']=digest(v)
        else:r[key]=v
    np.savez_compressed(path(s,k,d),**r)
    print(s,k,d,flush=True)
if __name__=='__main__':run(*job(int(sys.argv[1])))
