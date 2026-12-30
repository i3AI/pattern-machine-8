"""Exact enumeration, no data from the performance trials."""
import itertools
import numpy as np
def check():
    x,z,h=np.asarray(list(itertools.product((-1.,1.),repeat=3))).T
    for y in (x,h):
        d=z-x
        exact=.5*((y-x)**2-(y-z)**2)
        assert np.mean(exact)==np.mean(y*d)
        assert np.mean((y-x)*d)==np.mean(exact)+1
    # If swapped inputs and targets interact, even Outcome can fail.
    # An identity predictor has zero error for both arrangements.
    a=np.stack([x,z],1)
    da=a[:,::-1]-a
    assert np.mean((2*a*da).sum(1))==-4
    assert np.mean((da*da).sum(1))==4
    # Arbitrary fixed affine map and a permutation of a white input.
    g=np.random.default_rng(113)
    a=np.asarray(list(itertools.product((-1.,1.),repeat=7)))
    mat=g.normal(size=(7,7));bias=g.normal(size=7)
    y=a[:,::-1];e=y[:,[1,0,2,3,4,5,6]]-y
    p=a@mat+bias;dp=(a[:,[1,0,2,3,4,5,6]]-a)@mat
    dot=lambda u,v:(u*v).sum(1).mean()
    close=lambda u,v:np.testing.assert_allclose(u,v,atol=1e-12,rtol=1e-12)
    close(dot(p,dp),-.5*dot(dp,dp))
    exact=.5*(dot(y-p,y-p)-dot(y+e-p-dp,y+e-p-dp))
    close(exact,dot(p,e)+dot(y,dp)+dot(e,dp))
    print('Exact scalar, interacting and affine cases passed')
if __name__=='__main__':check()
