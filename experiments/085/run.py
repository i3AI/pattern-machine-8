from pathlib import Path
import sys,importlib,json
import numpy as np
from pm8.reconsider import simulate,descriptions,B,NAMES
from pm8.ongoing import statistics,encode
previous=importlib.import_module('experiments.084.run')
old=previous.old
N,T=old.N,old.T
digest=previous.digest
sensing=previous.sensing
SEEDS=range(88500,88512)
BASE=Path(__file__).resolve().parent
def job(i):return SEEDS[i%12],[8,32][i//24],i//12%2
def path(s,k,d):return BASE/'runs'/f'{s}-{k}-{d}.npz'
def read(*args):
    with np.load(path(*args)) as r:return dict(r)
def prepare(s,k,d):
    a,q,r=old.prepare(s,k,d)
    u,_,y,*_=old.base.experience(a)
    g=statistics(u[None],y[None])[0];e=r['cuts']
    left=np.r_[0,e[:-1]]
    completed=encode(g,np.maximum(left,e-64),e)
    key=encode(g,left,e)
    recalled=np.where((r['win']>0)[:,None],key[r['win']-1],q)
    desc=descriptions(q,completed,e,recalled,r['family'],s,k)
    return a,q,r,completed,desc
def run(s,k,d):
    a,q,r,comp,desc=prepare(s,k,d)
    truth,x,y,e,j=sensing(s,k,a,r)
    r.update(truth=truth,explore=e,draw=j,reward=y,input_sha=digest(x,q,a['opts'],a['cue'],comp),
             reply=desc[2],winners=desc[3],code_sha=digest(desc[0],desc[1],desc[4]))
    for label in ('draw','family','labels','obj','cur','visit','reply'):
        r[label]=r[label].astype('i2')
    r['best']=desc[0][:3].argmax(-1).astype('b')
    r['revised']=desc[1][:3].argmax(-1).astype('b')
    r['overlap']=(desc[0][:3]*desc[1][:3]).sum(-1)
    seq=[simulate(desc,a['cue'],r['mem'],r['sim'],a['opts'],y,x[l],e,j) for l in range(2)]
    for key in seq[0][0]:
        v=np.stack([z[0][key] for z in seq]);assert np.isfinite(v).all()
        r[key]=v
    r['fit_sha']=digest(*[v[1] for v in seq])
    np.savez_compressed(path(s,k,d),**r)
    print(s,k,d,flush=True)
if __name__=='__main__':run(*job(int(sys.argv[1])))
