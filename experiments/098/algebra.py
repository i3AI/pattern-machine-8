"""Algebra check only. No learner or recorded outcomes."""
from itertools import product
import numpy as np

def gate(x,y,z,a,b,i,j):
    u=x if (a>0)^bool(i) else y
    return u if (b>0)^bool(j) else z

cases=list(product((-1,1),repeat=5))
f=np.array([[gate(*signs,i,j) for i,j in product((0,1),repeat=2)] for signs in cases],float)
np.testing.assert_equal(f.mean(axis=0),0)
np.testing.assert_equal(f.T@f/32,np.eye(4)+.5*np.kron([[0,1],[1,0]],np.eye(2)))
x=np.column_stack([np.ones(32),f[:,:3]])
coef=np.linalg.lstsq(x,f[:,3],rcond=None)[0]
np.testing.assert_allclose(coef,[0,0,.5,0],atol=1e-12)
pred=.8*x@coef
mse=.9*((pred-f[:,3])**2).mean()+.1*((pred+f[:,3])**2).mean()
np.testing.assert_allclose(mse,.84)
print('32 sign assignments checked. Ideal historical linear mixture MSE',mse)
