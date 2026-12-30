import sys,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
from pm8.translate import METHODS,train,play,features
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prior',BASE.parent/'082'/'run.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
T=prior.T;DOM=prior.DOM;world=prior.world
SEEDS=range(88300,88312)
digest=prior.digest
def job(i):return SEEDS[i%12],[16,64][i//12]
def path(s,n):return BASE/'runs'/f'{s}-{n}.npz'
def read(s,n):
    with np.load(path(s,n)) as f:return dict(f)
def setup(s,n):
    r=prior.setup(s,n)
    rng=np.random.default_rng([s,n,83])
    phase=rng.integers(8,size=2*n)
    length=rng.integers(40,89,size=(308,2*n),dtype=np.int16)
    evict=rng.integers(24,size=length.shape,dtype=np.int16)
    evict[:24]=np.arange(24)[:,None]
    r.update(phase=phase,length=length,evict=evict)
    r['x']=prior.simulate(r,world(r)[3])
    r['noise_sha']=digest(r.pop('noise'))
    return r
def told(r):
    # All group changes are at physical multiples of 4096.
    return prior.ally(r,world(r)[0])
def record(s,n):
    r=setup(s,n)
    log,details=train(r,told(r),True)
    a,b,score,q=details
    r.update(chosen=log['chosen'],contacts=log['contacts'],slow_sha=digest(log['slow']),
             map_sha=digest(a['bank']),link_sha=digest(q))
    p=play(r,a)
    assert np.isfinite(p).all()
    r['digest']=digest(p)
    np.savez_compressed(path(s,n),**r)
    print(s,n,flush=True)
if __name__=='__main__':record(*job(int(sys.argv[1])))
