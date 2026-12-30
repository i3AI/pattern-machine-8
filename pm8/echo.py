"""Slow forecasts over local memories. Interval rows use the issuing site's own weights."""
import numpy as np
from pm8.contact import fit
from pm8.mosaic import field

METHODS='Echo Raw Error Shift Plain Equal Peer Told Local Recent Fast Known'.split()
K=24

def ridge(x,y):
    # Time first. Return one joint moment matrix per location.
    z=np.concatenate([x,y[...,None]],-1)
    return np.einsum('tni,tnj->nij',z,z)

def normal(q):
    return q/np.where((s:=np.linalg.norm(q,axis=-1,keepdims=True))<1e-10,1,s)

def evidence(x):
    # x: time by 2 rings of n sites. Never wrap one ring into another.
    t,n=x.shape[0]-1,x.shape[2]
    x=x.reshape(t+1,2*n)
    f=field(x[:-1].reshape(t,2,n)).reshape(t,2*n,3)
    g=np.stack([ridge(f[j:j+8],x[j+1:j+9]) for j in range(0,t,8)])
    bank=fit(g.reshape(-1,8,2*n,4,4).sum(1))
    j=np.arange(len(g))
    prefix=np.concatenate([np.zeros_like(g[:1]),g.cumsum(0)])
    recent=fit(prefix[j]-prefix[np.maximum(j-8,0)])
    half=np.stack([ridge(f[u+4:u+8],x[u+5:u+9]) for u in range(0,t,8)])
    fast=fit(prefix[j]-prefix[np.maximum(j-1,0)]+half[np.maximum(j-2,0)]*(j>=2)[:,None,None,None])
    size=np.clip((j-1)//8,0,K)
    idx=np.maximum((j-1)//8-K,0)[:,None]+np.arange(K)
    valid=np.arange(K)<size[:,None]
    idx=np.where(valid,idx,0)
    prev=np.concatenate([np.zeros_like(g[:1]),g[:-1]])
    def loss(m):
        a=np.empty((len(j),2*n,K))
        for l in range(K):
            w=bank[idx[:,l]]
            u=np.concatenate([w,-np.ones_like(w[...,:1])],-1)
            a[:,:,l]=np.einsum('tni,tnij,tnj->tn',u,m,u)/8
        a*=valid[:,None,:]
        avg=a.sum(-1)/np.maximum(size[:,None],1)
        return (avg[:,:,None]-a)*valid[:,None,:],avg
    own,err=loss(prev);target,next_err=loss(g)
    return dict(bank=bank,recent=recent,fast=fast), (idx,valid,own,target,err,next_err)

def choose(x,candidates,h,y,err,next_err):
    # One incumbent for each of the three criteria, then four independent trials.
    m,n=h.shape[:2]
    loc=np.arange(n)
    x=x.reshape(-1,n)
    raw=np.zeros((m,n,8));raw[1:]=x[:-9].reshape(m-1,8,n).transpose(0,2,1)
    dest=x[:-1].reshape(m,8,n).transpose(0,2,1)
    issued=np.empty((m//16,3,n),np.int16)
    keep=np.tile(candidates[0,:,0],(3,1))
    for j,trials in enumerate(candidates):
        issued[j]=keep
        ind=np.column_stack([keep.T,trials])
        s=slice(16*j,16*j+16)
        def select(score,i):
            k=score[:,[i,3,4,5,6]].argmax(1)
            return np.where(k==0,keep[i],trials[loc,k-1])
        align=np.einsum('tncf,tnf->nc',h[s][:,ind],y[s])
        cross=abs(np.einsum('tncf,tnf->nc',raw[s][:,ind],dest[s]))
        a=err[s][:,ind].transpose(1,2,0);b=next_err[s].T
        a=normal(a-a.mean(-1,keepdims=True));b=normal(b-b.mean(-1,keepdims=True))
        corr=np.einsum('nct,nt->nc',a,b)
        keep=np.stack([select(align,0),select(cross,1),select(corr,2)])
    return issued

def learn(a,b,y):
    m=len(a)
    g=np.empty((m,)+a.shape[1:2]+(3,3))
    for i,p in enumerate((a,b,y)):
        for j,q in enumerate((a,b,y)[:i+1]):
            g[:,:,i,j]=g[:,:,j,i]=np.einsum('tnk,tnk->tn',p,q)
    last=np.zeros_like(g[0])
    for t in range(m):
        new=.98*last+g[t]
        g[t]=last
        last=new
    w=fit(g)
    score=w[...,0,None]*a+w[...,1,None]*b
    return np.where((w==0).all(-1,keepdims=True),a,score),w

def train(x,candidates,told):
    logs,(idx,valid,own,dest,err,nerr)=evidence(x)
    h=normal(own);y=normal(dest)
    picks=choose(x,candidates,h,y,err,nerr)
    ids=picks.repeat(16,axis=0)
    t=np.arange(len(h))[:,None]
    v=h[t,ids[:,0]]
    order=(np.arange(K)[None,:]-valid.sum(1,keepdims=True)//2)%np.maximum(1,valid.sum(1,keepdims=True))
    shifted=np.take_along_axis(v,order[:,None,:],2)*valid[:,None,:]
    sel=[];coef=[]
    def commit(score):
        loc=np.where(valid[:,None,:],score,-np.inf).argmax(-1)
        sel.append(np.where(valid[:,1:2],idx[t,loc],-1).astype(np.int16))
    for k in range(8):
        if k in (5,6):
            commit(h+v if k==5 else v)
            continue
        if k==4:s,w=learn(own,own[t,ids[:,0]],dest)
        else:
            b=shifted if k==3 else h[t,told] if k==7 else h[t,ids[:,k]]
            s,w=learn(h,b,y)
        commit(s);coef.append(w)
    commit(h)
    logs.update(contacts=picks,chosen=np.stack(sel),slow=np.stack(coef))
    return logs

def project(record,known):
    n=record['x'].shape[2]
    x=record['x'][:-1]
    pick=record['chosen']
    weights=np.where(pick[...,None]<0,record['recent'],record['bank'][pick,np.arange(2*n)])
    weights=np.concatenate([weights,record['recent'][None],record['fast'][None]],0)
    w=weights.reshape(len(weights),-1,2,n,3)
    out=np.empty((2,len(METHODS),len(x),2,n))
    for j in range(8):
        first=(w*field(x[j::8])).sum(-1)
        out[0,:-1,j::8]=first
        out[1,:-1,j::8]=(w*field(first)).sum(-1)
    out[0,-1]=(known*field(x)).sum(-1)
    out[1,-1]=(known*field(out[0,-1])).sum(-1)
    return out[:,:,:-1]
