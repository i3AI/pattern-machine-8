"""Exact and differential checks, without running the learning experiment."""
import numpy as np
from itertools import product

def turn(v,w,d,angle):
    # d is a unit direction in the remaining coordinates
    s,c=np.sin(angle),np.cos(angle)
    x=w@d
    return c*v-s*x,w+np.outer(s*v+(c-1)*x,d)

def main():
    rng=np.random.default_rng(102)
    for _ in range(100):
        m,v,g=rng.normal(size=(3,64))
        u=rng.random(64)
        w,r=rng.normal(size=(2,64,8))
        d=rng.normal(size=8);d/=np.linalg.norm(d)
        H=r*v[:,None]-w*(g-u*(v-m))[:,None]
        def utility(angle):
            x,y=turn(v,w,d,angle)
            dx=x-m;dy=y-w
            return g*dx+(r*dy).sum(1)-.5*u*(dx**2+(dy**2).sum(1))
        step=1e-5
        np.testing.assert_allclose(H@d,(utility(step)-utility(-step))/(2*step),atol=1e-8,rtol=0)
        a,b=H[:32].mean(0),H[32:].mean(0)
        d=a/np.linalg.norm(a)
        numerical=(utility(step*np.linalg.norm(a))-utility(-step*np.linalg.norm(a)))/(2*step)
        np.testing.assert_allclose(a@b,numerical[32:].mean(),atol=1e-8,rtol=0)
    m,w,n=np.array(list(product([-1.,1.],repeat=3))).T
    for v,target in [(m,0.),(n,1.)]:
        slope=v*(n-w)
        assert slope.mean()==target
        assert np.mean(slope*slope)==2
        assert np.mean(np.outer(slope,slope))==target
        _,y=turn(v,w[:,None],np.ones(1),.2*target)
        actual=.5*np.mean((w-n)**2-(y[:,0]-n)**2)
        np.testing.assert_allclose(actual,np.sin(.2*target),atol=1e-14)
    print('100 rotation and cross-half checks passed. Same immediate value and single-example magnitude, different learning potential.')

if __name__=='__main__':main()
