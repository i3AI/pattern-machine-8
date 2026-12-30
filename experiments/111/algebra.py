"""Small analytic checks, no performance worlds."""
import numpy as np
from numpy.testing import assert_allclose as close

def verify():
    for r in [-3,-1,-.75,-.015,0.,.125,.5,1.,2.5]:
        s=np.clip(r,-1,1)
        prior=1 if r>=0 else -1
        eps=(1-abs(s))/2
        close(prior*(1-2*eps),s)
        close((1-eps)*(prior-s)**2+eps*(-prior-s)**2,1-s*s)
    for c in [.35,.8,1]:
        for b,w in [(0,c),(.4,.2),(.7,.05),(.2,.8)]:
            for mean in [1.,w]:
                step=np.zeros(2);success=0
                for a in [-1,1]:
                    for noise in [-1,1]:
                        prob=(1+a*mean)*(1+noise*c)/4
                        y=noise*a
                        step+=prob*(y-b-w*a)*np.array([1,a])
                        success+=prob*(y==1)
                D=np.array([[1,mean],[mean,1]])
                close(D@[-b,c-w],step,atol=1e-14)
                close(np.linalg.eigvalsh(D),[1-mean,1+mean],atol=1e-14)
                close(success,(1+mean*c)/2)
                if mean<1 and (b!=0 or w!=c):
                    assert step@[-b,c-w]>0
    print('Verified stochastic actuator, moment rank, expected update and cost')
if __name__=='__main__':verify()
