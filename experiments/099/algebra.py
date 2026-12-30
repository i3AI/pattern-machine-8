"""Pre-registration algebra only. Exhaust all signs for a tiny split route."""
from itertools import product
import numpy as np

rng=np.random.default_rng(899)
Q=np.linalg.qr(rng.normal(size=(3,3,3,3)))[0]
gain=rng.normal(size=(3,3))
def forward(d):
    state=np.zeros((3,2))
    state[0]=d
    out=[]
    for q,a in zip(Q,gain):
        # Coordinate 0 waits, 1 travels. Input readings are identical in both paths.
        state[:,1]=np.roll(state[:,1],1)
        old=(state**2).sum()
        v=np.einsum('sij,sj->si',q[:,:,1:],state)
        state=v[:,1:].copy()
        np.testing.assert_allclose((v**2).sum(),old,atol=1e-14)
        out.extend(v[:,0]*a)
    return np.array(out)
def backward(credit):
    state=np.zeros((3,2))
    for q,a,c in zip(Q[::-1],gain[::-1],credit.reshape(3,3)[::-1]):
        state=np.einsum('sij,si->sj',q[:,:,1:],np.column_stack([a*c,state]))
        state[:,1]=np.roll(state[:,1],-1)
    return state[0]
J=np.stack([forward(d) for d in np.eye(2)],axis=1)
H=J.T@J
assert abs(H[0,1])>1e-6
signs=np.array(list(product((-1.,1.),repeat=9)))
r=np.stack([backward(s) for s in signs])
np.testing.assert_allclose(r,signs@J,atol=1e-14)
np.testing.assert_allclose(r.T@r/len(signs),H,atol=1e-14)
for d in np.array([[1.,1.],[1.,-1.],[2.,0.]]):
    v=forward(d)
    estimates=(r@d)**2
    np.testing.assert_allclose(estimates.mean(),v@v)
    np.testing.assert_allclose(estimates.var(),2*((v@v)**2-(v**4).sum()))
    if d[1]:assert not np.isclose(v@v,np.diag(H)@(d*d))
print('512 sign vectors checked. Off-diagonal term',H[0,1])
