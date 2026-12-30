"""Synthetic checks only. No learning or scored worlds."""
import numpy as np
from numpy.testing import assert_allclose as close
def check():
    g=np.random.default_rng(108)
    def orth():return np.linalg.qr(g.normal(size=(2,9,9)))[0]
    U,V=orth(),orth()
    read=g.normal(size=(2,2));state=g.normal(size=(2,9));y=g.normal(size=4)
    def pair(U,V,y):
        v=state.copy();ret=[];p=[];diag=[]
        for k in range(2):
            u=v.copy();u[:,0]=read[k];u[:,4]=y[2*k:2*k+2]
            u[:,5:]=v[::-1,5:]
            z=np.einsum('ijk,ik->ij',U,u)
            s=np.ones_like(z);s[:,0]=np.where(z[:,0]<0,-1.,1.)
            v=np.einsum('ijk,ik->ij',V,z*s)
            diag.extend((V[:,4,:]*s*U[:,:,4]).sum(1))
            ret.extend(v[:,4]);p.extend(v[:,0])
        return np.array(ret),np.array(p),np.array(diag)
    I=np.tile(np.eye(9),(2,1,1))
    a,p,d=pair(I,I,y)
    close(a,y);close(d,1);close(p,pair(I,I,y*0)[1])
    # Transport to the prediction instead. An arbitrary lower state arrives
    # on port 4, independent of the top-down request.
    W=I.copy();W[:,[0,4]]=W[:,[4,0]]
    v,p,d=pair(I,W,y)
    close(p,y);close(d,0);close(v,pair(I,W,y*0)[0])
    def diff(h):
        return (pair(U,V,y+h)[0]-pair(U,V,y-h)[0])/(2e-6)
    J=np.array([diff(h) for h in 1e-6*np.eye(4)]).T
    close(J[:2,2:],0,atol=1e-10)
    close(J.diagonal(),pair(U,V,y)[2],atol=1e-9)
    # On each tick, distinct children do not yet see one another's messages.
    close(J[[0,1,2,3],[1,0,3,2]],0,atol=1e-10)
    # Holding all other inputs at the same child tick fixed, deleting
    # coordinate 4 is exact even when the nonlinear branch changes.
    raw=g.normal(size=(400,2,9))
    live=np.einsum('nij,tnj->tni',U,raw)
    zero=live-U[None,:,:,4]*raw[:,:,4,None]
    masked=raw.copy();masked[:,:,4]=0
    direct=np.einsum('nij,tnj->tni',U,masked)
    assert (zero[:,:,0]*live[:,:,0]<0).any()
    zero[:,:,0]=abs(zero[:,:,0]);direct[:,:,0]=abs(direct[:,:,0])
    close(np.einsum('ni,tni->tn',V[:,4],zero),np.einsum('ni,tni->tn',V[:,4],direct),atol=1e-14)
    G=np.diag(g.normal(size=4))
    signs=2*((np.arange(16)[:,None]>>np.arange(4))&1)-1
    close(np.mean(((signs@G.T)*(signs@J.T)).sum(1)),np.trace(G.T@J))
    for n in (16,80):
        for levels in (0,1,2):
            operations=sum((n>>l)*(64>>l) for l in range(levels+1))
            assert operations<64*n*4/3
            for l in range(levels):
                w=n>>l;s=64>>l
                indices=np.arange(w*s).reshape(s,w)
                packed=indices.reshape(s//2,2,w//2,2).transpose(0,2,1,3).reshape(s//2,w//2,4)
                assert np.array_equal(packed[0,0],[0,1,w,w+1])
                returned=packed.reshape(s//2,w//2,2,2).transpose(0,2,1,3).reshape(s,w)
                assert np.array_equal(returned,indices)
    print('Verified perfect echo, useful non-copy, causal diagonal, trace and all port schedules')
if __name__=='__main__':check()
