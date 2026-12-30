"""Translation across private predictive memories with staggered updates."""
import numpy as np
from pm8.mosaic import field
from pm8.contact import fit
from pm8.echo import normal,learn

METHODS='Translate Slopes Readings Age Index Wrong Told Fixed Local Recent Fast'.split()
K=24

def centered(v,mask):
    v=v*mask
    avg=v.sum(-1,keepdims=True)/np.maximum(mask.sum(-1,keepdims=True),1)
    return normal((v-avg)*mask)

def archive(r):
    # Indices are private serial numbers. Empty slots sort last.
    length,phase,evict=r['length'],r['phase'],r['evict']
    n=len(phase);m=(len(r['x'])-1)//8
    end=length.cumsum(0)
    issue=8*np.arange(m)[:,None]+phase
    admitted=(end+8-phase+7)//8
    slots=np.full((m,n,K),-1,np.int16)
    i,p=np.nonzero(admitted<m)
    slots[admitted[i,p],p,evict[i,p]]=i
    slots=np.maximum.accumulate(slots,axis=0)
    ids=np.sort(np.where(slots<0,len(end),slots),axis=-1)
    return issue,end, np.where(ids==len(end),-1,ids)

def features(r):
    x=r['x'];t=len(x)-1;n=len(r['phase']);p=np.arange(n)
    issue,end,ids=archive(r)
    f=field(x).reshape(t+1,n,3)
    z=np.concatenate([f[:-1],x[1:].reshape(t,n,1)],-1)
    # Cumulative moments make it possible to replay all local windows in parallel.
    z=np.einsum('tni,tnj->tnij',z,z)
    np.cumsum(z,axis=0,out=z)
    z=np.concatenate([np.zeros_like(z[:1]),z])
    def interval(a,b):return z[np.minimum(t,b),p]-z[np.maximum(0,np.minimum(t,a)),p]
    bank=fit(interval(end-r['length'],end))
    recent=fit(interval(issue-64,issue))
    fast=fit(interval(issue-12,issue))
    previous=interval(issue-8,issue);future=interval(issue,issue+8)
    del z
    mask=ids>=0
    w=bank[ids,p[:,None]]*mask[...,None]
    def scores(g):
        v=np.empty_like(ids,dtype=float)
        for j in range(K):
            u=w[:,:,j]
            v[:,:,j]=2*(u*g[...,:3,3]).sum(-1)-np.einsum('tni,tnij,tnj->tn',u,g[...,:3,:3],u)
        return centered(v/8,mask)
    own=scores(previous)
    target=scores(future)*(issue[...,None]+8<=t)
    inner=lambda h:normal(np.einsum('tnkf,tnk->tnf',w,h))
    code=np.stack([inner(own),normal(fit(previous)),normal(f[issue,p])])
    mid=(2*end-r['length'])[ids,p[:,None]]
    return dict(ids=ids,w=w,h=own,y=target,code=code,goal=inner(target),mid=mid,
                bank=bank,recent=recent,fast=fast)

def transmit(v,phase,j,other):
    # The sender has refreshed for this period iff its phase is no later than ours.
    k=j-(phase[other]>phase[:,None])
    return v[np.maximum(0,k),other]*(k>=0)[...,None]

def routes(r,a,told):
    phase=r['phase'];n=len(phase);p=np.arange(n)
    jmax=a['h'].shape[0]
    keep=np.tile(r['trials'][0,:,0],(3,1))
    src=np.empty((jmax//16,3,n),np.int16)
    pred=np.zeros((4,jmax,n,3))
    grams=np.zeros((3,n,5,3,6));special=np.zeros((n,3,6))
    for j in range(jmax):
        if j%16==0:
            src[j//16]=keep
            ids=np.concatenate([keep[:,:,None],np.broadcast_to(r['trials'][j//16],(3,n,4))],-1)
            errors=np.zeros((3,n,5))
            grams[:,:,1:]=0
        if j:special[told[j]!=told[j-1]]=0
        q=np.stack([transmit(a['code'][l],phase,j,ids[l]) for l in range(3)])
        s=transmit(a['code'][0],phase,j,told[j,:,None])[:,0]
        w=np.linalg.solve(grams[...,:3]+np.eye(3),grams[...,3:])
        f=np.einsum('...i,...ij->...j',q,w)
        pred[:3,j]=f[:,:,0]
        u=np.linalg.solve(special[...,:3]+np.eye(3),special[...,3:])
        pred[3,j]=np.einsum('ni,nij->nj',s,u)
        y=a['goal'][j]
        active=(8*j+phase+8<=jmax*8)
        errors+=((f-y[:,None])**2).sum(-1)*active[:,None]
        if j==jmax-1:break
        grams*=.98
        grams[...,:3]+=q[...,None]*q[...,None,:]
        grams[...,3:]+=q[...,None]*y[:,None,None,:]
        special*=.98
        special[...,:3]+=s[:,:,None]*s[:,None,:]
        special[...,3:]+=s[:,:,None]*y[:,None,:]
        if j%16==15 and j+1<jmax:
            win=errors.argmin(-1)
            keep=np.take_along_axis(ids,win[...,None],axis=2)[...,0]
            grams[:,:,0]=grams[np.arange(3)[:,None],p,win]
    return src,pred

def age(r,a):
    phase=r['phase'];n=len(phase);p=np.arange(n);m=len(a['h'])
    keep=r['trials'][0,:,0]
    dest=np.empty_like(a['h']);logs=[]
    for j in range(m):
        if j%16==0:
            logs.append(keep);ids=np.column_stack([keep,r['trials'][j//16]])
            gain=np.zeros((n,5))
        k=j-(phase[ids]>phase[:,None])
        valid=(a['ids'][np.maximum(0,k),ids]>=0)&(k>=0)[...,None]
        # Vectorized nearest midpoint search with disjoint bins per sender.
        bins=np.arange(n*5).reshape(n,5,1)*40000
        arr=(np.where(valid,a['mid'][np.maximum(0,k),ids],30000)+bins).ravel()
        query=a['mid'][j,:,None,:]+bins
        last=np.maximum(0,valid.sum(-1,keepdims=True)-1)
        hi=np.minimum(np.searchsorted(arr,query)-np.arange(n*5).reshape(n,5,1)*K,last)
        lo=np.maximum(0,hi-1)
        off=np.arange(n*5).reshape(n,5,1)*K
        selected=np.where(query-arr[lo+off]<=arr[hi+off]-query,lo,hi)
        value=np.take_along_axis(a['h'][np.maximum(0,k),ids],selected,axis=-1)*valid[:,:,:1]
        v=centered(value,a['ids'][j,:,None,:]>=0)
        dest[j]=v[:,0]
        gain+=np.einsum('nsk,nk->ns',v,a['y'][j])
        if j%16==15:keep=ids[p,gain.argmax(1)]
    return np.stack(logs),dest

def train(r,told,detail=False):
    a=features(r);src,q=routes(r,a,told)
    date,v=age(r,a)
    logs={'contacts':np.concatenate([src,date[:,None]],1)}
    t=np.arange(len(a['h']))[:,None]
    peer=src[:,0].repeat(16,axis=0)
    k=t-(r['phase'][peer]>r['phase'])
    mask=a['ids']>=0
    picks=[];slow=[];details=[]
    def select(score):
        loc=np.where(mask,score,-np.inf).argmax(-1)
        picks.append(np.where(mask[:,:,1],np.take_along_axis(a['ids'],loc[...,None],-1)[...,0],-1))
    for l in range(8):
        if l==3:b=v
        elif l==4:b=centered(a['h'][np.maximum(k,0),peer]*(k>=0)[...,None],mask)
        else:
            if l<3:f=q[l]
            elif l==5:f=np.roll(q[0],1,axis=-1)
            elif l==6:f=q[3]
            else:f=a['code'][0,np.maximum(k,0),peer]*(k>=0)[...,None]
            b=centered(np.einsum('tnkf,tnf->tnk',a['w'],f),mask)
        score,w=learn(a['h'],b,a['y'])
        if detail and l==0:details=[a,b,score,q]
        select(score);slow.append(w)
    select(a['h'])
    logs.update(chosen=np.stack(picks).astype(np.int16),slow=np.stack(slow))
    return logs,details

def play(r,a):
    n=len(r['phase']);t=len(r['x'])-1;p=np.arange(n)
    issued=np.where(r['chosen'][...,None]<0,a['recent'],a['bank'][r['chosen'],p])
    allw=np.concatenate([issued,a['recent'][None],a['fast'][None]])
    out=np.empty((2,len(METHODS),t-1,2,n//2))
    x=r['x']
    for j in range(0,t-1,256):
        u=np.arange(j,min(j+256,t-1))
        k=(u[:,None]-r['phase'])//8
        w=(allw[:,k,p]*(k>=0)[...,None]).reshape(len(METHODS),len(u),2,n//2,3)
        pred=(w*field(x[u])).sum(-1)
        out[0,:,u[0]:u[-1]+1]=pred
        out[1,:,u[0]:u[-1]+1]=(w*field(pred)).sum(-1)
    return out
