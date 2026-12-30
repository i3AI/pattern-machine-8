from pathlib import Path
import importlib,sys,time,json
import numpy as np
from pm8.cofit import Consumer,predict,recent
from pm8.requests import decide
from pm8.glimpse import digest
step=importlib.import_module('experiments.061.run').step
BASE=Path(__file__).resolve().parent
T,F,B=512,384,32
D=T*B
SEEDS=np.arange(89300,89316)
LABELS=['Store8','Queue8','Store32','Queue32']
NAMES=['Joint','State','Pool','One','Raw','Stale','Off','Private','Idle','DropA','DropB','DropOther','Given']
K=len(NAMES)
def job(i):return SEEDS[i%4*4:i%4*4+4],(8,32)[i//8],i//4%2
def read(i):
    with np.load(BASE/'runs'/f'{i:02d}.npz') as z:return dict(z)
def individual(seed,n,w):
    r=np.random.default_rng([93,seed,n])
    signs=-np.ones((T,6))
    for t in range(1,T):
        signs[t]=signs[t-1]*np.where(r.random(6)<.1,-1,1)
        if t>=F:signs[t,:2]=1 if (t-F)%16<8 else -1
        elif min(signs[t,:2])==1:signs[t,:2]=signs[t-1,:2]
    groups=r.permutation(np.repeat(np.arange(4),n//4))
    link=np.array([[g,r.integers(2,6)] if g<2 else r.choice(np.arange(2,6),2,replace=False) for g in groups]+[[0,1]])
    axes=np.linalg.qr(r.normal(size=(n+1,4,2)))[0]
    z=signs[:,link]
    coeff=(1.2*np.einsum('tuj,ukj->tuk',z,axes)).reshape(T,n+1,2,2)
    cue=r.normal(size=(T,B,n+1,2)).clip(-2,2)
    gain=np.einsum('tbui,tuij->tbuj',cue,coeff).clip(-2,2)
    goals=r.choice([-.7,.7],size=cue.shape)
    cmd=r.choice([-1,1],size=cue[0].shape).astype('i1')
    eta=r.normal(0,.05,cue.shape)
    noise=[]
    for proc,m in [(w,n),(1-w,1)]:
        dim=(D,8,m,2)
        noise.append(r.random(dim) if proc else r.normal(0,.13,dim))
    return signs,groups,link,axes,cue,gain,goals,cmd,eta,*noise
def world(i):
    seeds,n,w=job(i)
    arrays=list(zip(*(individual(seed,n,w) for seed in seeds)))
    return [np.stack(v) if k<9 else np.stack(v,axis=2) for k,v in enumerate(arrays)]
def mse(x):return (x*x).mean(-1)
def simulate(i):
    seeds,n,w=job(i);s=len(seeds)
    env=world(i)
    signs,groups,link,axes,cue,gain,goals,cmd,eta,hnoise,rnoise=env
    u=n+1
    # During withdrawal we advance helpers only. The recipient has no further updates.
    hstate=np.zeros((s,2*n,2));state=np.zeros((s,1,2))
    fast=np.zeros((s,T,u,4));persistent=np.empty_like(fast)
    raw=np.zeros((s,T,n,4));hc=np.empty((s,T,2))
    actor=np.zeros_like(cue,dtype='i1')
    observations=np.zeros_like(cue)
    pre=np.empty((s,F,B,2))
    fit=Consumer(s*u,2,2);delivered=None
    def batch(v):return v.swapaxes(1,2).reshape(s*u,B,-1)
    for t in range(T):
        if t==F-1:
            keep=fit.total.w.reshape(s,u,5)[:,-1].copy()
        if t>=F:fit.total.w[u-1::u,:,0]=keep
        persistent[:,t]=fit.total.w[:,1:,0].reshape(s,u,4)
        x=batch(cue[:,t]).copy()
        slope=fit.predict(x,x)[0].reshape(s,u,B,2).swapaxes(1,2)
        a=actor[:,t]
        a[:]=decide(slope*goals[:,t],slope**2) if t else cmd
        if t>=F:a[:,:,-1]=0
        if t<F:pre[:,t]=slope[:,:,-1]
        act=np.concatenate((a[:,:,:n],np.zeros_like(a[:,:,:n])),2)
        hy=np.empty_like(act,dtype=float)
        for b in range(B):
            k=t*B+b
            hstate,hy[:,b]=step(w,hstate,np.tile(gain[:,t,b,:n],(1,2,1))*act[:,b],np.tile(hnoise[k],(1,1,2,1)),np.tile(eta[:,t,b,:n],(1,2,1)))
            if t<F:
                state,v=step(1-w,state,gain[:,t,b,-1:]*a[:,b,-1:],rnoise[k],eta[:,t,b,-1:])
                observations[:,t,b,-1:]=v
        hc[:,t]=mse(hy-np.tile(goals[:,t,:,:n],(1,1,2,1))).reshape(s,B,2,n).mean((1,3))
        observations[:,t,:,:n]=hy[:,:,:n]
        if t:
            z=t-1
            if t>=F-1:delivered[u-1::u]=0
            r=recent(*fit.waiting,delivered).reshape(s,u,4)
            if t>=F-1:r[:,-1]=0
            fast[:,z]=r
            raw[:,z]=delivered.reshape(s,u,4,8).mean(-1)[:,:n]
        # Exclude the recipient's outstanding command history from all future learning.
        if t>=F-1:
            if fit.waiting is not None:
                for q in fit.waiting:q[u-1::u]=0
            x[u-1::u]=0
        fit.finish(x.copy(),batch(a).copy(),delivered)
        delivered=batch(observations[:,t]).sum(-1,keepdims=True)
    pred,coef,residual,best=predict(fast,persistent,raw,groups,signs,F)
    maps=np.stack([pred[k] for k in NAMES],2)
    slopes=np.einsum('stbi,stkim->stbkm',cue[:,F:,:,-1],maps.reshape(s,T-F,K,2,2))
    target=goals[:,F:,:,-1,None]
    actions=decide(slopes*target,slopes**2);actions[:,:,:,8]=0
    start=state.copy()
    y=np.empty_like(slopes);hist=np.empty_like(y)
    for t in range(F,T):
        for b in range(B):
            j=t-F;hist[:,j,b]=state
            state,y[:,j,b]=step(1-w,state,gain[:,t,b,-1:]*actions[:,j,b],rnoise[t*B+b],eta[:,t,b,-1:])
    noise=rnoise[F*B:].reshape(T-F,B,8,s,1,2).transpose(2,3,0,1,4,5)
    plus,minus=[step(1-w,hist,gain[:,F:,:,-1:]*v,noise,eta[:,F:,:,-1:])[1] for v in (1,-1)]
    cost=mse(y-target)
    effect=mse(slopes-(plus-minus)*.5)
    stats=dict(cost=cost.mean(2),effect=effect.mean(2),active=(actions!=0).mean((2,4)),
               before=mse(observations[:,F-64:F,:,-1]-goals[:,F-64:F,:,-1]).mean((1,2)))
    diff=(cost[:,:8,:,0]-cost[:,:8,:,7]).reshape(s,-1)
    times=np.column_stack((np.tile([0,63,64,128,255,256,384,4095],(s,1)),diff.argmax(1),diff.argmin(1)))
    ix=(np.arange(s)[:,None],times//B,times%B)
    ex={k:v[ix] for k,v in dict(y=y,goal=target[:,:,:,0],input=cue[:,F:,:,-1],slope=slopes,plus=plus,minus=minus,action=actions).items()}
    out=dict(signs=signs,groups=groups,link=link,axes=axes,actor=actor,actions=actions,fast=fast,persistent=persistent,
        raw=raw,hc=hc,weights=coef,best=best,residual=residual,maps=maps,start=start,times=times,**stats,**ex)
    for name,v in [('world',env),('factual',[observations]),('paths',[hist,y,slopes,plus,minus])]:
        out[name+'_sha']=np.array([digest(*v)],'V32')
    return out
if __name__=='__main__':
    t=time.time();i=int(sys.argv[1])
    out=simulate(i)
    np.savez_compressed(BASE/'runs'/f'{i:02d}.npz',**out)
    print('ran',i,round(time.time()-t,1),flush=True)
