"""A sufficiency identity and its limit, using finite balanced signs.
No training runs or outcome-dependent choices of configuration.
"""
from itertools import product
import numpy as np

def project(f,g):
    return f@np.linalg.lstsq(f,g,rcond=None)[0]

def check():
    x,z,h,w=np.array(list(product((-1.,1.),repeat=4))).T
    a,b=.5,.25
    g=a*((a*z+b*x)-a*z)
    np.testing.assert_allclose(project(np.stack([z,z*0+1],1),g),0.,atol=1e-14)
    sender=project(np.stack([z,x],1),g)
    relay=project(np.stack([z,h,w,h*z,h*w,h*h],1),g)
    np.testing.assert_allclose([(x@p)/len(x) for p in [g,sender,relay]],[a*b,a*b,0],atol=1e-14)
    print('Desired change, local reconstruction, relay reconstruction',a*b,a*b,0)
    rng=np.random.default_rng(104)
    def q():return np.linalg.qr(rng.normal(size=(9,9)))[0]
    def grad(g,u,v,inp):
        pre=inp@u.T
        y=pre.copy();y[:,0]=np.abs(y[:,0])
        out=np.pad(g,((0,0),(5,0)))
        dy=out@v
        dy[:,0]*=np.where(pre[:,0]<0,-1,1)
        return np.stack([dy.T@inp,out.T@y])
    for i in range(50):
        inp=rng.normal(size=(64,9))
        if i%2:inp[:,8]=inp[:,2] # singular feature covariance
        u,v=q(),q()
        g=rng.normal(size=(64,4))
        s=np.where((inp@u.T)[:,0:1]<0,-1,1)
        approx=project(np.hstack([inp,inp*s]),g)
        assert np.linalg.norm(g-approx)>1
        np.testing.assert_allclose(grad(approx,u,v,inp),grad(g,u,v,inp),atol=1.e-10,rtol=0)
    print('Verified local gradient identity on 50 full and rank-deficient designs')
if __name__=='__main__':check()
