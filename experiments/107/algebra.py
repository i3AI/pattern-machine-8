"""Synthetic transformations only. No fitted models or measured performance."""
from basis import *
from numpy.testing import assert_allclose as close
g=np.random.default_rng(107)
n=9
def orth(*shape):return np.linalg.qr(g.normal(size=shape))[0]
Q=orth(n,4,4)
Q[1,:,0]*=-1
out=np.repeat(np.eye(9)[None],n,axis=0)
out[:,5:,5:]=Q
inp=np.roll(out,1,axis=0)
J=orth(41,n,9,9)
# Include private changes of coordinates in the unobserved, retained subspace.
hidden=orth(n,4,4)
out[:,1:5,1:5]=inp[:,1:5,1:5]=hidden
a,b=fingerprint(J,7)
aa,bb=fingerprint(out@J@inp.transpose(0,2,1),7)
close(aa,a@Q.transpose(0,2,1),atol=1e-12)
close(bb,Q[:,None]@b@np.roll(Q,1,0).transpose(0,2,1)[:,None],atol=1e-12)
for k in [0,1,2,4,8]:
    x,y=inherit(a,b,k),inherit(aa,bb,k)
    close(y,Q@x,atol=1e-12)
    turn,s=match(x,y)
    close(turn,Q.transpose(0,2,1),atol=1e-10)
# Abstract impulse descriptors for one anchored sender and three pure relays.
A=np.zeros((4,4,4));B=np.zeros((4,4,4,4))
A[0]=.5*np.eye(4)
B[1:,0]=np.eye(4)
for d in range(4):
    assert np.array_equal(np.linalg.matrix_rank(inherit(A,B,d)),[4]*(d+1)+[0]*(3-d))
# Balanced signs give no average first derivative of a product.
p=np.array([[u,v] for u in (-1,1) for v in (-1,1)])
assert not p[:,::-1].mean(0).any() and np.mean(p.prod(1)**2)==1
print('Verified 45 rotated interfaces, a 3-hop rank example and the pure-product limit')
