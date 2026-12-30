import numpy as np
from pathlib import Path
import sys
from pm8.movement import Movement,MODELS
BASE=Path(__file__).resolve().parent
SEEDS=range(86600,86616)
JOBS=[(d,c) for d in (4,16) for c in ('Drift','Ring')]
N,B,G,L,H=4608,32,1024,1536,3584
TICKS=np.array([1024,1535,1536,1663,2048,3072,3583,3584,3711,4096,4607])
METRICS=['Cost','Matched','Map','Own']

def draw(s,d):
    r=np.random.default_rng([s,d,66])
    ortho=lambda:np.linalg.qr(r.normal(size=(d,d)))[0]
    a,p,q=ortho(),ortho(),ortho()
    rot=np.kron(np.eye(d//2),np.array([[0.,1.],[-1.,0.]]))
    maps=np.stack((a,q@rot@q.T@a))
    noise=lambda scale:r.normal(0,scale,(N+1,d))
    signs=lambda n:r.choice([-1.,1.],(n,d))
    return dict(maps=maps,p=p,eps=noise(.2),nx=noise(.04),ny=noise(.04),test=noise(1),nt=noise(.04),
                goal=np.repeat(.7*signs(N//B),B,axis=0),random=np.vstack((.4*signs(G),.18*signs(N-G))))

def path(s,d,c):return BASE/'runs'/f'{s}-{d}-{c}.npz'
def load(s,d,c):
    with np.load(path(s,d,c)) as f:return dict(f)
def batch(d,c,hide=False):
    rows=[draw(s,d) for s in SEEDS]
    a={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    m=len(rows)
    unit=Movement(m,d)
    z=np.zeros((m,9,d));previous=z
    logs={k:[] for k in ['x','y','pred','common','test','target','effect']}
    loss=np.empty((m,N,9,4));cmd=np.empty((m,N,9,d))
    current=lambda t:a['maps'][:,int(L<=t<H)]
    measure=lambda t:z@current(t)+a['nx'][:,None,t]
    x=measure(0)
    y=z@a['p']+a['ny'][:,None,0]
    for t in range(N):
        mat=current(t)
        unit.b[:,7]=mat
        test=a['test'][:,t,None]@mat+a['nt'][:,None,t]
        target=a['test'][:,t,None]@a['p']
        u,p,f=unit.issue(x,test[:,0],a['goal'][:,t],a['random'][:,t],t<G)
        cmd[:,t]=u
        if t in TICKS:
            for k,v in zip(logs,(x,y,p,f,test[:,0],target[:,0],unit.b)):
                logs[k].append(v.copy())
        bg=.9*z if c=='Drift' else 1.45*z-.72*previous
        previous,z=z,bg+u+a['eps'][:,None,t]
        nxt=z@a['p']+a['ny'][:,None,t+1]
        loss[:,t,:,0]=((nxt-a['goal'][:,None,t])**2+.05*u*u).mean(-1)
        loss[:,t,:,1]=((f-target)**2).mean(-1)
        loss[:,t,:,2]=((unit.b-mat[:,None])**2).sum(-1).mean(-1)
        loss[:,t,:,3]=((p-y)**2).mean(-1)
        if t%B==0:panels=[]
        panels.append(np.full_like(y,np.nan) if hide and t>=G else y)
        x=measure(t+1);y=nxt
        if (t+1)%B==0:
            unit.learn(x,np.stack(panels) if t<G else None)
    logs={k:np.stack(v,axis=1) for k,v in logs.items()}
    for i,s in enumerate(SEEDS):
        yield dict(seed=s,d=d,c=c,cmd=cmd[i],loss=loss[i],reader=unit.reader.w.reshape(m,9,d+1,d)[i],
                   **{k:v[i] for k,v in logs.items()})
if __name__=='__main__':
    d,c=JOBS[int(sys.argv[1])]
    for rec in batch(d,c):
        np.savez_compressed(path(rec['seed'],d,c),**rec)
    print(d,c,'saved')
