"""One simultaneous change to each sensor's coordinate system from local error functions."""
import numpy as np
from pm8.contact import predict


def quadratic(X,residual,w):
    # The constant part is the error with this input's contribution removed.
    h=residual-(X@w[...,None])[...,0]
    a=np.concatenate([X,h[...,None]],axis=-1)
    return a.swapaxes(-1,-2)@a


def cost(G,w):
    x=np.column_stack([w,np.ones(len(w))])
    return np.einsum('ni,nij,nj->n',x,G,x)


def propose(raw,addr,weights,matrix,method,permutation):
    private,delta,r=weights
    m=len(raw)
    w=matrix.reshape(-1,3)
    # Only the prefix through tick 31 is available.
    v=raw[:,:,:32]
    coords=(matrix@v).reshape(-1,32)
    win=np.lib.stride_tricks.sliding_window_view(coords,4,axis=1)[:,:25]
    triples=np.lib.stride_tricks.sliding_window_view(v,4,axis=2)[:,:,:25,:].transpose(0,2,1,3)
    p=private+(delta[:,:,:5]*r[:,:,None]).sum(1)
    k=delta[:,:,5:]*r[:,:,None]
    residual=(win@p[:,1:,None])[...,0]+p[:,:1]-coords[:,7:]
    residual+=(win[addr]@k[...,None])[...,0].sum(1)
    row=np.arange(3*m)//3
    selfX=np.einsum('ntij,nj->nti',triples[row],p[:,1:])-v[row,:,7:].swapaxes(1,2)
    otherX=np.einsum('nktij,nkj->nkti',triples[addr//3],k)
    mine=quadratic(selfX,residual,w)
    messages=quadratic(otherX,residual[:,None,:],w[addr])
    incoming=np.zeros_like(mine)
    np.add.at(incoming,addr,messages)
    G=mine+incoming
    if method=='Own':G=mine
    if method=='Shuffle':G=mine+incoming.reshape(m,3,4,4)[permutation].reshape(-1,4,4)
    now=cost(G,w)
    if method=='Sign':
        # Same separate per-coordinate decision as 045.
        alt=cost(G,-w)
        accepted=2*alt<now
        result=np.where(accepted[:,None],-w,w).reshape(-1,3,3)
    else:
        fit=np.linalg.solve(G[:,:3,:3]+np.eye(3),(w-G[:,:3,3])[...,None])[...,0]
        a,_,b=np.linalg.svd(fit.reshape(m,3,3))
        candidate=a@b
        alt=cost(G,candidate.reshape(-1,3))
        accepted=np.repeat(2*alt.reshape(m,3).sum(1)<now.reshape(m,3).sum(1),3)
        result=np.where(accepted.reshape(m,3,1),candidate,matrix)
    return result,np.stack([now,alt],axis=1).reshape(m,3,2)


def issue(raw,matrix,post,addr,weights):
    private,delta,r=weights
    m=len(raw)
    old=(matrix@raw).reshape(-1,128)
    new=(post@raw).reshape(-1,128)
    windows=lambda x:np.lib.stride_tricks.sliding_window_view(x,4,axis=1)[:,:121]
    z=windows(new)
    issued=z.copy()
    issued[:,:29]=windows(old)[:,:29]
    x=np.concatenate([np.ones((m*3,121,1)),issued],2)
    local,d=predict(x,issued[addr],private,delta)
    pred=local+(d.swapaxes(1,2)@r[...,None])[...,0]
    out=post.swapaxes(1,2)@pred.reshape(m,3,121)
    out[:,:,:29]=matrix.swapaxes(1,2)@pred[:,:29].reshape(m,3,29)
    y=new[:,7:]
    outcome=y.copy()
    outcome[:,:29]=old[:,7:36]
    x[:,:29,1:]=z[:,:29]
    return out,outcome-local,d,x,z[addr],y
