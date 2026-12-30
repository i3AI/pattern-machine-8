"""Balanced sign identities, not a trial of learned models."""
from itertools import product
import numpy as np
def check():
    rows=[]
    for pi,x,y,c,g,f in product((-1,1),repeat=6):
        w=.9 if f==1 else .1
        z=pi*f*(x if c==1 else y)
        # Inversion and control are the same sign test given the same slope.
        if x!=y:
            for slope in (-1,1):
                assert (z*slope==c)==(pi*f*x*g*slope==g)
        rows.append((w,x!=y,z*pi*x==c,z*pi==c,pi*f*(pi*g if c==1 else y)==g,f==1))
    w,active,ideal,constant,blind,oracle=np.array(rows).T
    means=[np.average(v,weights=w*a) for v,a in [(ideal,active),(constant,active),(blind,1),(oracle,1)]]
    np.testing.assert_allclose(means,[.9,.5,.7,.9])
    p=lambda u:abs(u+.1)-.5*u
    assert p(.001)>p(0)>p(-.001) and p(-1)>p(1)
    print('Selector inversion, constant slope, blind edit, informed edit',means)
if __name__=='__main__':check()
