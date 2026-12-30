from pathlib import Path
import sys,importlib,json
import numpy as np
from pm8.relevance import NAMES,B,END,M,act
prior85=importlib.import_module('experiments.085.run')
old=prior85.old;prepare=prior85.prepare;sensing=prior85.sensing;digest=prior85.digest
N=old.N;T=old.T;SEEDS=range(88700,88712)
BASE=Path(__file__).resolve().parent
def job(i):return SEEDS[i%12],[8,32][i//24],i//12%2
def path(s,k,d):return BASE/'runs'/f'{s}-{k}-{d}.npz'
def read(*args):
    with np.load(path(*args)) as r:return dict(r)
def world(s,k,d):
    t=np.arange(N);rng=np.random.default_rng([87,s])
    ctx=rng.choice([-1,1],N)
    noise=rng.normal(size=(N,3))*[.08,.48,.10]
    distress=.08*rng.normal(size=N)
    goal=rng.choice([-1,1],N//32).repeat(32)*np.where(t<3072,.4,.85)
    goal[END:]=0
    need=((t>=2304)&(t<4352)).astype(int)
    delay=np.where((t>=1536)&(t<3584),7,3)
    tone=((t>=2048)&(t<4096))^bool(d)
    mix=np.linalg.qr(np.random.default_rng([s,k,87]).normal(size=(k,k)))[0]
    extra=np.zeros((N+1,k-3));lam=np.linspace(.99,.55,k-3)
    eta=rng.normal(size=(k-3,N)).T*np.sqrt(1-lam**2)
    for j in range(N):extra[j+1]=lam*extra[j]+eta[j]
    return dict(ctx=ctx,noise=noise,distress=distress,goal=goal,need=need,delay=delay,tone=tone,mix=mix,extra=extra)
def run(s,k,d):
    a,q,r,comp,desc=prepare(s,32,d)
    truth,x,y,e,j=sensing(s,32,a,r)
    env=world(s,k,d)
    logs=act(desc,a['cue'],r['mem'],r['sim'],a['opts'],y,x[0],e,j,**env)
    r.update(truth=truth,explore=e,draw=j,reward=y,input_sha=digest(x,q,a['opts'],a['cue'],comp),
             reply=desc[2],winners=desc[3],code_sha=digest(desc[0],desc[1],desc[4]))
    for label in ('draw','family','labels','obj','cur','visit','reply'):
        r[label]=r[label].astype('i2')
    r['best']=desc[0][:3].argmax(-1).astype('b')
    r['revised']=desc[1][:3].argmax(-1).astype('b')
    r['overlap']=(desc[0][:3]*desc[1][:3]).sum(-1)
    r.update(**env)
    for label,v in logs.items():
        assert np.isfinite(v).all()
        if label in ('pred','future','obs','fast','coeff'):
            r[label+'_sha']=digest(v)
            if label=='coeff':r['horizon']=(1+abs(v[:,:,8]).argmax(-1)).repeat(B,1).astype('b')
            if label not in ('pred','future'):continue
            v=np.take_along_axis(v,logs['choice'][...,None],-1)[...,0]
        r[label]=v
    np.savez_compressed(path(s,k,d),**r)
    print(s,k,d,flush=True)
if __name__=='__main__':run(*job(int(sys.argv[1])))
