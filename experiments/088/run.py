from pathlib import Path
import sys,importlib,json
import numpy as np
from pm8.inquiry import NAMES,B,END,M,act
prior85=importlib.import_module('experiments.085.run')
old=prior85.old;prepare=prior85.prepare;sensing=prior85.sensing;digest=prior85.digest
N=old.N;T=old.T;SEEDS=range(88800,88812)
BASE=Path(__file__).resolve().parent
def job(i):return SEEDS[i%12],[8,32][i//24],i//12%2
def path(s,k,d):return BASE/'runs'/f'{s}-{k}-{d}.npz'
def read(*args):
    with np.load(path(*args)) as r:return dict(r)
prior87=importlib.import_module('experiments.087.run')
def world(s,k,d):
    env=prior87.world(s,k,d)
    rng=np.random.default_rng([88,s])
    times=np.arange(0,END,8)+rng.integers(0,8,END//8)
    polarity=rng.choice([-1,1],END//8)
    rng=np.random.default_rng([s,k,88])
    motor=np.linalg.qr(rng.normal(size=(k,k)))[0]
    random=rng.normal(size=(len(times),k));random/=np.linalg.norm(random,axis=1,keepdims=True)
    return dict(**env,times=times,polarity=polarity,motor=motor,random=random)
def pack(logs):
    data={}
    for name,v in logs.items():
        assert np.isfinite(v).all(),name
        data[name+'_sha']=digest(v)
        if name in ('pred','future'):
            data[name]=np.take_along_axis(v,logs['choice'][...,None],-1)[...,0]
        if name in ('choice','port','muted','forced','cmd','diag','projection'):data[name]=v
        if name=='coeff':data['horizon']=(1+abs(v[:,:,8]).argmax(-1)).repeat(B,1).astype('b')
    return data
def load(s,k,d):
    a,q,r,comp,desc=prepare(s,32,d)
    truth,x,y,e,j=sensing(s,32,a,r)
    env=world(s,k,d)
    r.update(truth=truth,explore=e,draw=j,reward=y,input_sha=digest(x,q,a['opts'],a['cue'],comp),
             reply=desc[2],winners=desc[3],code_sha=digest(desc[0],desc[1],desc[4]))
    for label in ('draw','family','labels','obj','cur','visit','reply'):
        r[label]=r[label].astype('i2')
    r['best']=desc[0][:3].argmax(-1).astype('b')
    r['revised']=desc[1][:3].argmax(-1).astype('b')
    r['overlap']=(desc[0][:3]*desc[1][:3]).sum(-1)
    r.update(**env)
    args=desc,a['cue'],r['mem'],r['sim'],a['opts'],y,x[0],e,j
    return r,args,env
def run(s,k,d):
    r,args,env=load(s,k,d)
    rows=[pack(act(*args,**env,blocked=b)) for b in [False,True]]
    for name in rows[0]:
        r[name]=np.stack([a[name] for a in rows])
    np.savez_compressed(path(s,k,d),**r)
    print(s,k,d,flush=True)
if __name__=='__main__':run(*job(int(sys.argv[1])))
