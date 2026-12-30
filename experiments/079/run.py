import sys,hashlib,importlib
from pathlib import Path
import numpy as np
from pm8.reuse import attach,messages
prior=importlib.import_module('experiments.078.run')
BASE=Path(__file__).resolve().parent
N=4096;B=64;SEEDS=range(87900,87912)
NAMES='Reuse Frozen Private Random Raw Matched Blank Given Old'.split()
def job(i):return SEEDS[i%12],[8,32][i//24],i//12%2
def path(s,k,d):return BASE/'runs'/f'{s}-{k}-{d}.npz'
def read(*args):
    with np.load(path(*args)) as r:return dict(r)
def new(s,k,r):
    rng=np.random.default_rng([s,k,79])
    f=k*3//4
    table=rng.normal(size=(f,4));table-=table.mean(0)
    partition=rng.integers(f,size=len(r['ends']))
    noise=rng.normal(0,.15,(N,4))
    opts=prior.unit(rng.normal(size=(N,6,4)))
    mask=np.zeros((64,64),bool)
    for row in mask:row[rng.choice(64,8,replace=False)]=True
    projection=np.linalg.qr(rng.normal(size=(36,8)))[0]
    other=partition[r['obj'][2048:]]
    group=np.stack([r['family'][2048:],other])
    group[0,1536:2560]=other[1536:2560]
    target=table[group]+noise
    pay=(opts[None]*target[:,:,None]).sum(-1)
    return dict(options=opts,feedback=mask.ravel(),projection=projection,group=group,table=table,target=target,outcomes=pay)
def source(a,q,r):
    return [prior.simulate(q,r['labels'],a['cue'],r['mem'],r['sim'],a['opts'],p) for p in r['pay']]
def run(s,k,d):
    a,q,r=prior.prepare(s,k,d)
    src=source(a,q,r)
    # Store all source decisions, full Direct maps and the other control maps by digest.
    for key in src[0]:
        v=np.stack([x[key] for x in src])
        if key in ('fast','slow'):
            r['hash_'+key]=np.frombuffer(hashlib.sha256(v.tobytes()).digest(),np.uint8)
            v=v[:,:,0]
        r['src_'+key]=v
    q=q[2048:];r.update(new(s,k,r));r['query']=q
    msg=messages(q,r['src_slow'],r['projection'])
    r['message']=msg
    results=[attach(msg,q,g,r['options'],p,r['feedback'],k*3//4) for g,p in zip(r['group'],r['outcomes'])]
    for key in results[0]:r[key]=np.stack([x[key] for x in results])
    np.savez_compressed(path(s,k,d),**r)
    print(s,k,d,flush=True)
if __name__=='__main__':run(*job(int(sys.argv[1])))
