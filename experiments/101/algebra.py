"""No optimization. Verify a one-hop receiver and later, disjoint linear listeners."""
from itertools import product
import numpy as np
r=np.random.default_rng(101)
signs=list(product((-1.,1.),repeat=2))
for _ in range(100):
    m,n=r.normal(size=(2,63))
    A,B=r.normal(size=(2,63))
    x,y=r.normal(size=(2,63))
    def loss(m,n):
        return .5*np.sum((x-A*m)**2+(y-B*n)**2)
    g,h=A*(x-A*m),B*(y-B*n)
    u,v=A*A,B*B
    choices=[]
    for a,b in signs:
        p,q=a*n-m,b*m-n
        slope=g@p+h@q
        val=slope-.5*(u@(p*p)+v@(q*q))
        choices.append(val)
        np.testing.assert_allclose(val,loss(m,n)-loss(a*n,b*m),atol=1e-11)
        step=1e-5
        np.testing.assert_allclose(slope,(loss(m-step*p,n-step*q)-loss(m+step*p,n+step*q))/(2*step),atol=1e-8)
    assert signs[np.argmax(choices)]==(np.sign(n@(g+u*m)),np.sign(m@(h+v*n)))
m,n=np.array(signs).T
A=B=np.ones(4)
x,y=m,n
assert loss(m,n)==0 and loss(n,m)/4==2
print('400 exchanges matched direct losses and derivatives. A zero slope can hide a loss of two.')
