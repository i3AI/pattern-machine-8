from pathlib import Path
import sys
import numpy as np
from pm8.synergy import *
BASE=Path(__file__).resolve().parent
SEEDS=range(86800,86816)
JOBS=[(p,c) for p in (12,32) for c in ('Drift','Ring')]
N,D,G,E,J,L,S,H,T=5120,768,1536,2048,2080,2560,3328,4096,4608
METRICS=['A','B','Joint','ReadA','ReadB','Energy']
def draw(s,p):
    rng=np.random.default_rng([s,p,68])
    r=2+(s-86800)%3
    k=2*r
    ortho=lambda n:np.linalg.qr(rng.normal(size=(n,n)))[0]
    motor=ortho(p)[:,:k]
    initial=ortho(p)
    q=ortho(k)
    turn=initial.copy()
    turn[:k]=q@np.kron(np.eye(r),np.array([[0.,1.],[-1.,0.]]))@q.T@initial[:k]
    panel=np.zeros((p,2,4))
    panel[:r,0]=ortho(4)[:r]
    panel[r:k,1]=ortho(4)[:r]
    active=np.arange(p)<k
    signs=lambda n:rng.choice([-1.,1.],size=n)
    mask=np.ones((N+1,p),bool)
    first=np.arange(G,N,32)+rng.integers(8,24,size=(N-G)//32)
    ids=(first[:,None]+np.arange(8)).ravel()
    mask[ids]=rng.random((len(ids),p)).argsort(1)<p//2
    noise=lambda scale:rng.normal(0,scale,(N+1,p))
    a=dict(maps=np.stack([initial,turn]),panel=panel.reshape(p,8),active=active,
           motor=np.pad(motor,((0,0),(0,p-k))),random=ortho(p),
           init=rng.normal(size=p)*(~active),eps=noise(1)*np.where(active,.20,np.sqrt(1-.99**2)),
           nx=noise(.04),ny=rng.normal(0,.04,(N+1,8)),practice=.4*signs((G,p)),
           goal=np.repeat(.7*signs((N//32,2,4)),32,axis=0),test=noise(1),nt=noise(.04),
           mask=mask,ticks=np.sort(np.r_[first[::16]+7,E,E+31,J,L,S,H,T,N-1]))
    return a

def path(s,p,c):return BASE/'runs'/f'{s}-{p}-{c}.npz'
def load(s,p,c):
    with np.load(path(s,p,c)) as f:return dict(f)
def batch(p,c,hide=False,fixed=False):
    records=[draw(s,p) for s in SEEDS];m=len(records)
    a={k:np.stack([r[k] for r in records]) for k in records[0]}
    current=lambda t:a['maps'][:,int(not fixed and L<=t<H)]
    active=a['active'][:,None]
    z=np.repeat(a['init'][:,None],K,axis=1)
    prev=np.zeros_like(z)
    def observe(t):
        x=z@current(t)+a['nx'][:,None,t]
        mask=a['mask'][:,None,t]
        if hide:x=np.where(mask,x,np.nan)
        return np.where(mask,x,0)
    panel=lambda t:(z@a['panel']+a['ny'][:,None,t]).reshape(m,K,2,4)
    def step(t,u):
        nonlocal prev,z
        bg=.9*z if (c=='Drift')!=(S<=t<H) else 1.45*z-.72*prev
        prev,z=z,np.where(active,bg,.99*z)+u@a['motor']+a['eps'][:,None,t]
    x=observe(0);y=panel(0)
    xs=[x[:,0]];ys=[y[:,0,0]]
    for t in range(D):
        step(t,a['practice'][:,None,t])
        x=observe(t+1);y=panel(t+1)
        xs.append(x[:,0]);ys.append(y[:,0,0])
    xs=np.stack(xs,axis=1);ys=np.stack(ys,axis=1)
    basis,gain,benefit=[np.stack(v) for v in zip(*(select(a['practice'][i,:D],xs[i],ys[i],a['random'][i],a['motor'][i,:,:int(active[i].sum())]) for i in range(m)))]
    unit=Skills(basis)
    logs={k:[[] for _ in SEEDS] for k in ('x','y','pred','code','forecast','common')}
    at={t:np.where((a['ticks']==t).any(axis=1))[0] for t in np.unique(a['ticks'])}
    cmd=np.empty((m,N-G,K,p));loss=np.empty((m,N-G,K,6))
    for t in range(D,N):
        if t%32==0:
            w=unit.weights()
            b=unit.effect.w[:,1:].reshape(m,K,p,p)
            taught=[]
        pred,u,code,f=unit.issue(x,a['mask'][:,t],a['goal'][:,t],a['practice'][:,t] if t<G else None,J<=t<T,w)
        feedback=y
        if hide:
            feedback=np.full_like(y,np.nan)
            if t<G:feedback[:,:,0]=y[:,:,0]
            if E<=t<J:feedback[:,:,1]=y[:,:,1]
        if t<G or E<=t<J:taught.append(feedback[:,:,int(t>=G)])
        if t>=G:
            cmd[:,t-G]=u
            inp=rows(a['test'][:,t],current(t))+a['nt'][:,t]
            v=project(inp[:,None],b);v[:,4]=inp
            common=rows(v[:,:,None],w[:,:,:,1:])+w[:,:,:,0]
            target=rows(a['test'][:,t],a['panel']).reshape(m,1,2,4)
            if t in at:
                for i in at[t]:
                    for k,vv in zip(logs,(x,y,pred,code,f,common)):logs[k][i].append(vv[i].copy())
        step(t,u)
        x=observe(t+1);y=panel(t+1)
        if t>=G:
            err=((y-a['goal'][:,None,t])**2).mean(-1)
            energy=.05*(u*u).sum(-1)/8
            loss[:,t-G]=np.stack((err[:,:,0]+energy,err[:,:,1]+energy,err.mean(-1)+energy,
                                  ((common[:,:,0]-target[:,:,0])**2).mean(-1),((common[:,:,1]-target[:,:,1])**2).mean(-1),energy),axis=-1)
        if t%32==31:
            unit.learn(x,np.stack(taught,axis=1) if taught else None,int(t>=G))
    for i,s in enumerate(SEEDS):
        yield dict(seed=s,p=p,c=c,basis=basis[i],gain=gain[i],benefit=benefit[i],reader=w[i],
                   cmd=cmd[i],loss=loss[i],ticks=a['ticks'][i],**{k:np.stack(v[i]) for k,v in logs.items()})
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for a in batch(p,c):np.savez_compressed(path(a['seed'],p,c),**a)
    print(c,p,'saved',flush=True)
