from pathlib import Path
import sys
import numpy as np
from pm8.recruit import *
BASE=Path(__file__).resolve().parent
SEEDS=range(87100,87116)
JOBS=[(p,c) for p in (12,36) for c in ('Drift','Ring')]
C,G,N=1536,2304,4608
ORDER=np.array([0,1,2,0,3,1,2,3,0,2,1,0])

def draw(s,p):
    rng=np.random.default_rng([s,p,71])
    k=p//3;h=8 if p==12 else 16
    def ortho(d):
        q,r=np.linalg.qr(rng.normal(size=(d,d)))
        return q*np.sign(np.diag(r))
    motor=ortho(p)[:,:k];sense=ortho(p)
    panel=np.zeros((p,h));panel[:k]=ortho(h)[:k]
    maps=np.zeros((4,p,p));maps[0,:,:k]=motor
    for i in range(1,4):maps[i,:,:k]=motor@ortho(k)
    limits=np.arange(13)*384
    limits[1:-1]+=rng.integers(-48,49,11)
    setting=np.repeat(ORDER,np.diff(limits))
    eps=rng.normal(size=(G+N,p))*np.where(np.arange(p)<k,.20,np.sqrt(1-.99**2))
    eps[G+64:G+128,:k]*=3
    return dict(maps=maps,sense=sense,panel=panel,limits=limits,setting=setting,
                init=rng.normal(size=p)*(np.arange(p)>=k),eps=eps,
                nx=rng.normal(0,.04,(G+N+1,p)),ny=rng.normal(0,.04,(G+N+1,h)),
                u=.4*rng.choice([-1.,1.],(G,p)),goal=np.repeat(.7*rng.choice([-1.,1.],(N//8,h)),8,axis=0),
                ticks=np.r_[0,80,(limits[1:-1,None]+[0,15,192]).ravel(),N-1])
def path(s,p,c):return BASE/'runs'/f'{s}-{p}-{c}.npz'
def load(s,p,c):
    with np.load(path(s,p,c)) as f:return dict(f)

def batch(p,c,hide=False):
    records=[draw(s,p) for s in SEEDS]
    a={k:np.stack([r[k] for r in records]) for k in records[0]}
    if hide:a['ny'][:,C:]=np.nan
    n=len(records);k=p//3
    z=a['init'][:,None].copy();previous=np.zeros_like(z)
    def obs(t):return z@a['sense']+a['nx'][:,None,t]
    def target(t):return z@a['panel']+a['ny'][:,None,t]
    def base(t):
        new=.99*z
        new[:,:,:k]=.9*z[:,:,:k] if c=='Drift' else 1.45*z[:,:,:k]-.72*previous[:,:,:k]
        return new+a['eps'][:,None,t]
    x=np.empty((n,G+1,p));y=np.empty((n,C,a['panel'].shape[2]))
    for t in range(G):
        x[:,t]=obs(t)[:,0]
        if t<C:y[:,t]=target(t)[:,0]
        previous,z=z,base(t)+a['u'][:,t:t+1]@a['maps'][:,0]
    x[:,G]=obs(G)[:,0]
    P,B,reader,f,initial,var,v,e=practice(x,y,a['u'])
    store=Store(initial,var,v,e)
    true=P[:,None].swapaxes(-1,-2)@a['maps']@a['sense'][:,None]@B[:,None].swapaxes(-1,-2)
    z=np.repeat(z,M,axis=1);previous=np.repeat(previous,M,axis=1)
    now=project(obs(G),B[:,None])
    old=np.repeat(project(x[:,G-1],B)[:,None],M,axis=1)
    loss=np.empty((n,N,M,3));fork=np.empty((n,N))
    cmd=np.empty((n,N,M,p));selected=np.empty((n,N,3),np.int8)
    blocks=[];candidates=[];examples={}
    idx=np.arange(n)
    for j in range(N):
        t=j+G;letter=a['setting'][:,j];motor=a['maps'][idx,letter]
        if j%32==0:candidates.append(store.candidate.copy())
        response=store.select(true[idx,letter],initial)
        selected[:,j]=store.slot
        baseline=np.concatenate((now,old),axis=2)@f[:,1:]+f[:,:1]
        u=command(baseline,response,P[:,None],reader[:,None],a['goal'][:,None,j])
        u[:,7]=0
        alt=command(baseline[:,0],store.candidate[:,0],P,reader,a['goal'][:,j])
        if 64<=j<128:u[:]=0;alt[:]=0
        cmd[:,j]=u
        v=u@P
        pred=(baseline+rows(v,response))@reader[:,1:]+reader[:,:1]
        pred[:,7]=0
        reading=obs(t)
        previous,z=z,base(t)+u@motor
        nxt=project(obs(t+1),B[:,None])
        outcome=target(t+1);goal=a['goal'][:,None,j]
        effort=(u*u).mean(2)*p/goal.shape[2]
        loss[:,j,:,0]=((outcome-goal)**2).mean(2)+.05*effort
        loss[:,j,:,1]=((pred-outcome)**2).mean(2)
        loss[:,j,:,2]=effort
        altpanel=outcome[:,0]+rows(rows(alt-u[:,0],motor),a['panel'])
        fork[:,j]=((altpanel-goal[:,0])**2).mean(1)+.05*(alt**2).sum(1)/goal.shape[2]
        i,l=np.nonzero(a['ticks']==j)
        if len(i):
            for name,item in [('x',reading),('y',outcome),('pred',pred),('prob',store.prob),('alt',altpanel),('altcmd',alt)]:
                if name not in examples:examples[name]=np.empty((*a['ticks'].shape,*item.shape[1:]))
                examples[name][i,l]=item[i]
        admission=store.update(v,nxt-baseline)
        if admission is not None:blocks.append(admission)
        old,now=now,nxt
    arrays=dict(P=P,B=B,reader=reader,f=f,initial=initial,var=var,cmd=cmd,loss=loss,fork=fork,selected=selected,
                admitted=np.stack(blocks,1).astype(np.int8),candidate=np.stack(candidates,1),limits=a['limits'],ticks=a['ticks'],**examples)
    for i,s in enumerate(SEEDS):
        yield dict(seed=s,p=p,c=c,**{k:v[i] for k,v in arrays.items()})
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for r in batch(p,c):np.savez_compressed(path(r['seed'],p,c),**r)
    print(p,c,'saved',flush=True)
