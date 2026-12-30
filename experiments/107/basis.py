"""Time-averaged impulse responses in local public coordinates."""
import numpy as np

def fingerprint(jac,lag):
    # Jacobians indexed by origin, site, output, input. Input 0 is private.
    t=len(jac)-lag
    assert t>0
    start=jac[:t]
    incoming=[0,5,6,7,8]
    buf=start[:,:,1:5,:][...,incoming]
    terms=[start[:,:,5:,:][...,incoming].mean(0)]
    for k in range(1,lag+1):
        now=jac[k:k+t,:,:,1:5]
        terms.append((now[:,:,5:,:]@buf).mean(0))
        buf=now[:,:,1:5,:]@buf
    a=np.stack(terms,axis=1)
    return a[...,0],a[...,1:]

def inherit(A,B,depth):
    levels=[A]
    for _ in range(depth):
        prev=np.roll(levels[-1],1,axis=0)
        current=np.zeros_like(A)
        for k in range(A.shape[1]):
            current[:,k:]+=np.einsum('nij,nlj->nli',B[:,k],prev[:,:A.shape[1]-k])
        levels.append(current)
    return np.stack(levels,axis=1).reshape(len(A),-1,4).transpose(0,2,1)

def match(old,donor):
    cross=old@donor.swapaxes(-1,-2)
    u,s,vh=np.linalg.svd(cross)
    return u@vh,s
