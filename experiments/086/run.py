from pathlib import Path
import sys,importlib,json
import numpy as np
from pm8.commitment import NAMES,B,END,M,run as act
prior85=importlib.import_module('experiments.085.run')
old=prior85.old;prepare=prior85.prepare;sensing=prior85.sensing;digest=prior85.digest
N=old.N;T=old.T;SEEDS=range(88600,88612)
BASE=Path(__file__).resolve().parent
def job(i):return SEEDS[i%12],[8,32][i//24],i//12%2
def path(s,k,d):return BASE/'runs'/f'{s}-{k}-{d}.npz'
def read(*args):
    with np.load(path(*args)) as r:return dict(r)
def world(s,k,d):
    t=np.arange(N);rng=np.random.default_rng([86,s,k])
    ctx=rng.choice([-1,1],N)
    noise=rng.normal(size=N)
    goal=np.zeros(N);goal[3072:END]=.85*rng.choice([-1,1],64).repeat(32)
    delay=np.where((t>=1536)&(t<3584),7,3)
    tone=((t>=2048)&(t<4096))^bool(d)
    return dict(ctx=ctx,noise=noise,goal=goal,delay=delay,tone=tone)
def run(s,k,d):
    a,q,r,comp,desc=prepare(s,k,d)
    truth,x,y,e,j=sensing(s,k,a,r)
    env=world(s,k,d)
    logs,weights,_=act(desc,a['cue'],r['mem'],r['sim'],a['opts'],y,x[0],e,j,**env)
    r.update(truth=truth,explore=e,draw=j,reward=y,input_sha=digest(x,q,a['opts'],a['cue'],comp),
             reply=desc[2],winners=desc[3],code_sha=digest(desc[0],desc[1],desc[4]))
    for label in ('draw','family','labels','obj','cur','visit','reply'):
        r[label]=r[label].astype('i2')
    r['best']=desc[0][:3].argmax(-1).astype('b')
    r['revised']=desc[1][:3].argmax(-1).astype('b')
    r['overlap']=(desc[0][:3]*desc[1][:3]).sum(-1)
    r.update(**env,fit_sha=digest(*weights))
    for label,v in logs.items():
        assert np.isfinite(v).all()
        if label in ('pred','future'):
            r[label+'_sha']=digest(v)
            v=np.take_along_axis(v,np.stack([logs['choice'],(logs['choice']+1)%8],-1),-1)
        r[label]=v
    np.savez_compressed(path(s,k,d),**r)
    print(s,k,d,flush=True)
if __name__=='__main__':run(*job(int(sys.argv[1])))
