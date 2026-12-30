from pathlib import Path
import sys
import numpy as np
from pm8.complete import Loop,MODELS,K,rows,project
BASE=Path(__file__).resolve().parent
SEEDS=range(86700,86716)
JOBS=[(d,c) for d in (4,16) for c in ('Drift','Ring')]
N,B,G,L,S,H=4608,32,1024,1536,2560,3584
METRICS=['Cost','Own','Common']
def draw(s,d):
    r=np.random.default_rng([s,d,67])
    ortho=lambda:np.linalg.qr(r.normal(size=(d,d)))[0]
    a,p,q=ortho(),ortho(),ortho()
    rot=np.kron(np.eye(d//2),np.array([[0.,1.],[-1.,0.]]))
    maps=np.stack((a,q@rot@q.T@a))
    noise=lambda scale:r.normal(0,scale,(N+1,d))
    signs=lambda n:r.choice([-1.,1.],(n,d))
    a=dict(maps=maps,p=p,eps=noise(.2),nx=noise(.04),ny=noise(.04),test=noise(1),nt=noise(.04),
                goal=np.repeat(.7*signs(N//B),B,axis=0),random=np.vstack((.4*signs(G),.18*signs(N-G))))
    mask=np.ones((N+1,d),bool)
    start=np.arange(G,N,B)+r.integers(8,24,(N-G)//B)
    ids=(start[:,None]+np.arange(8)).ravel()
    mask[ids]=r.random((len(ids),d)).argsort(1)<d//2
    a.update(mask=mask,ticks=np.sort(np.r_[start[::16],start[::16]+7,L-1,L,S,H,N-1]))
    return a

def path(s,d,c):return BASE/'runs'/f'{s}-{d}-{c}.npz'
def load(s,d,c):
    with np.load(path(s,d,c)) as f:return dict(f)
def batch(d,c,poison=False,learner=Loop):
    a0=[draw(s,d) for s in SEEDS]
    a={k:np.stack([r[k] for r in a0]) for k in a0[0]}
    m=len(a0)
    unit=learner(m,d)
    z=np.zeros((m,K,d));previous=z
    loss=np.empty((m,N,K,3));cmd=np.empty((m,N,K,d))
    logs={k:[[] for _ in SEEDS] for k in ('x','y','pred','prior','local','code','effect')}
    at={t:np.where((a['ticks']==t).any(axis=1))[0] for t in np.unique(a['ticks'])}
    current=lambda t:a['maps'][:,int(L<=t<H)]
    def observe(t):
        x=z@current(t)+a['nx'][:,None,t]
        visible=a['mask'][:,None,t]
        if poison:x[:,:7]=np.where(visible,x[:,:7],np.nan)
        x[:,:7]=np.where(visible,x[:,:7],0.)
        x[:,8]=0
        return x
    x=observe(0)
    y=z@a['p']+a['ny'][:,None,0]
    for t in range(N):
        p,u,f,q,code=unit.issue(x,a['mask'][:,t],a['goal'][:,t],a['random'][:,t],t<G)
        cmd[:,t]=u
        if t in at:
            for i in at[t]:
                for k,v in zip(logs,(x,y,p,f,q,code,unit.b)):logs[k][i].append(v[i].copy())
        test=rows(a['test'][:,t],current(t))+a['nt'][:,t]
        w=unit.reader.w.reshape(m,K,d+1,d)
        common=rows(project(test[:,None],unit.b),w[:,:,1:])+w[:,:,0]
        bg=.9*z if (c=='Drift')!=(S<=t<H) else 1.45*z-.72*previous
        previous,z=z,bg+u+a['eps'][:,None,t]
        nxt=z@a['p']+a['ny'][:,None,t+1]
        loss[:,t,:,0]=((nxt-a['goal'][:,None,t])**2+.05*u*u).mean(-1)
        loss[:,t,:,1]=((p-y)**2).mean(-1)
        loss[:,t,:,2]=((common-a['test'][:,t,None]@a['p'])**2).mean(-1)
        if t%B==0:panels=[]
        panels.append(y if t<G or not poison else np.full_like(y,np.nan))
        x=observe(t+1);y=nxt
        if (t+1)%B==0:
            unit.learn(x,np.stack(panels,axis=1) if t<G else None)
    for i,s in enumerate(SEEDS):
        yield dict(seed=s,d=d,c=c,cmd=cmd[i],loss=loss[i],reader=unit.reader.w.reshape(m,K,d+1,d)[i],
                   mask=a['mask'][i,:N],ticks=a['ticks'][i],**{k:np.stack(v[i]) for k,v in logs.items()})
if __name__=='__main__':
    d,c=JOBS[int(sys.argv[1])]
    for rec in batch(d,c):
        np.savez_compressed(path(rec['seed'],d,c),**rec)
    print(d,c,'saved')
