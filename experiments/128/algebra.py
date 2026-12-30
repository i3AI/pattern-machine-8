"""Preflight alone. Dense reference in this file is never in the acting learner."""
import numpy as np
def trial(n):
    gen=np.random.default_rng([128,1001,n])
    count=n//2-1
    A,B=np.linalg.qr(gen.normal(size=(2,count-1,4,2)))[0].swapaxes(-1,-2)
    W=gen.normal(size=(count,4,4))*.25
    X=np.empty((count,4,n));X[:n//4]=np.eye(n).reshape(-1,4,n)
    X[n//4:]=0
    for j in range(count-1):
        p=n//4+j//2;sl=slice(2*(j%2),2*(j%2)+2)
        X[p,sl]=A[j]@X[j]
    def output(x):
        f=np.einsum('jkl,jl->jk',W,x)
        for j in reversed(range(count-1)):
            p=n//4+j//2;ix=2*(j%2)
            f[j]+=B[j].T@f[p,ix:ix+2]
        return f[:n//4].ravel()
    J=np.column_stack([output(X[:,:,k]) for k in range(n)])
    # Physical residual and propensity weighting.
    y=gen.normal(size=n);x=gen.normal(size=n);r=y-J@x
    d=gen.normal(size=n);prob=gen.choice([.25,.5,.75],size=n//2)
    # Average exactly over the four equal intervals of the draw.
    # Shared uniforms across pairs suffice by linearity of the estimator.
    def feedback(residual):
        b=np.zeros((count,4));b[:n//4]=residual.reshape(-1,4)
        for j in range(count-1):
            p=n//4+j//2;ix=2*(j%2)
            b[p,ix:ix+2]=B[j]@b[j]
        G=np.empty_like(W);D=W.copy();h=np.einsum('jkl,jk->jl',W,b)
        G[-1]=W[-1].T@W[-1]
        for j in reversed(range(count-1)):
            p=n//4+j//2;ix=2*(j%2);sl=slice(ix,ix+2)
            C=B[j].T@D[p,sl,sl]@A[j]
            D[j]+=C
            cross=W[j].T@C
            G[j]=W[j].T@W[j]+cross+cross.T+A[j].T@G[p,sl,sl]@A[j]
            h[j]+=A[j].T@h[p,sl]
        use=slice(n//4)
        strength=np.diagonal(G[use]-D[use].transpose(0,2,1)@D[use],axis1=1,axis2=2).ravel()
        slope=(h[use]-np.einsum('jkl,jk->jl',D[use],b[use])).ravel()
        return strength,slope
    q,g=feedback(r)
    effects=[]
    for k in range(n):
        keep=np.arange(n)//4!=k//4
        xx=x.copy();xx[k]-=d[k]
        diff=y-output(X@xx)
        effects.append((diff[keep]**2-r[keep]**2).sum())
        np.testing.assert_allclose(q[k],J[keep,k]@J[keep,k],atol=1e-12)
    checked=0.
    for u in (.125,.375,.625,.875):
        w=np.column_stack([(u<prob)/prob,(u>=prob)/(1-prob)]).ravel()
        checked+=feedback(w*r)[1]/4
    np.testing.assert_allclose(g,checked,atol=1e-12)
    np.testing.assert_allclose(2*d*g+d*d*q,effects,atol=1e-11)
    print(n,'dense deletion max absolute error',np.max(np.abs(np.asarray(effects)-2*d*g-d*d*q)))
if __name__=='__main__':
    for n in (16,32,128,512):trial(n)
