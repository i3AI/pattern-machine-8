"""Local causal interpretation of ambiguous gaps with a spatial history."""
import hashlib
import numpy as np
from pm8.transfer import step
from pm8.contact import fit
METHODS='Loop Fresh Context Wrong Persist Add Flat Lean Given Copy Old'.split()
B=64
def neighbors(a):
    left=np.roll(a,1,axis=-2);left[...,0,:]*=-1
    right=np.roll(a,-1,axis=-2);right[...,-1,:]*=-1
    return np.stack([left,a,right],-1)
def history(y):
    prev=np.pad(y,((0,0),(4,0)))
    x=neighbors(prev)
    return np.concatenate([x[:,4-i:4-i+y.shape[1]] for i in range(1,5)],-1)
def apply(x,w):return (x*w[...,None,:]).sum(-1)
def inputs(c,a,p,h):
    def expand(x):return np.stack((x,x*a,x*a*a),-1)
    local=expand(c);upper=expand(p);old=expand(h[...,1])
    wide=np.concatenate([local,(h[...,None]*np.stack([np.ones_like(a),a,a*a],-1)[...,None,:]).reshape(*c.shape,36)],-1)
    return [np.concatenate((local,upper),-1),local,upper,
            np.concatenate((local,expand(np.roll(p,len(p)//2,axis=0))),-1),
            np.concatenate((local,old),-1),np.stack((c,p),-1),wide,np.concatenate((local,h,old[...,1:]),-1)]
def forward(y,c,isolated=False):
    # Arrays have pair as the first dimension and time as the second.
    m,n=y.shape;h=history(y)
    def gram(k):return np.zeros((m,k+1,k+1))
    size=1 if isolated else 8
    context=gram(12)
    lower=[gram(d) for d in [6,3,3,6,6,2,39,17][:size]]
    r=1 if isolated else 9
    future=np.zeros((r,m,16,16))
    estimate=np.zeros((2,1 if isolated else 11,m,n));prior=np.empty((m,n))
    dig=[];pending=None
    for t in range(0,n,B):
        ix=slice(t,t+B);x=h[:,ix];d=y[:,ix];a=np.abs(d);cue=c[:,ix]
        wc=fit(context);wl=[fit(g) for g in lower];wf=fit(future)
        if t==4096:old=(wc,wl[0],wf[0])
        digest=hashlib.sha256()
        for w in (wc,*wl,wf):digest.update(w.tobytes())
        dig.append(np.frombuffer(digest.digest(),np.uint8))
        p=apply(x,wc);prior[:,ix]=p
        phi=inputs(cue,a,p,x)[:size]
        now=estimate[0,:r,:,ix]
        for j in range(size):now[j]=np.clip(apply(phi[j],wl[j]),-a,a)
        if not isolated:
            now[8]=d
            estimate[:,9,:,ix]=x[...,1]
            if t>=4096:
                q=apply(x,old[0])
                z=inputs(cue,a,q,x)[0]
                frozen=np.clip(apply(z,old[1]),-a,a)
                estimate[0,10,:,ix]=frozen
                estimate[1,10,:,ix]=apply(np.concatenate([x,neighbors(frozen)],-1),old[2])
        features=np.concatenate([np.broadcast_to(x,(r,*x.shape)),neighbors(now)],-1)
        estimate[1,:r,:,ix]=apply(features,wf)
        context=step(context,x,d,.8)
        lower=[step(g,u,d,.8) for g,u in zip(lower,phi)]
        # Each target d_i is paired with a previously issued row at i-1.
        rows=features[:,:,:-1]
        if pending is not None:rows=np.concatenate([pending,rows],2)
        pending=features[:,:,-1:].copy()
        future=step(future,rows,np.broadcast_to(d[:,-rows.shape[2]:],rows.shape[:-1]),.8)
    return estimate,prior,np.stack(dig)
