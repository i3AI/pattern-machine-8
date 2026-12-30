from itertools import product
import numpy as np
r=np.random.default_rng(100)
signs=np.array(list(product([-1.,1.],repeat=3)))
x,y,c=signs.T
features=np.stack([x*c,y*c],1)
s,t=(x+y)/np.sqrt(2),(x-y)/np.sqrt(2)
m,n=(t+c)/np.sqrt(2),(t-c)/np.sqrt(2)
choice=(s+abs(m)-abs(n))/np.sqrt(2)
np.testing.assert_allclose(choice,np.where(c>0,x,y))
risk=lambda p:np.mean(1+p*p-1.6*choice*p)
np.testing.assert_allclose([risk(.4*(x+y)),risk(.8*choice)],[.68,.36])
np.testing.assert_allclose(features.T@(.8*choice)/8,[.4,-.4])
a,b=r.normal(size=(2,300,9))
u,v=[np.linalg.qr(r.normal(size=(9,9)))[0] for _ in range(2)]
def fold(x):
    z=x@u.T
    z[:,0]=abs(z[:,0])
    return z@v.T
norm=lambda x:np.sum(x*x,axis=-1)
np.testing.assert_allclose(norm(a),norm(fold(a)))
np.testing.assert_allclose(norm(a-b)-norm(fold(a)-fold(b)),4*np.maximum(-(a@u[0])*(b@u[0]),0),atol=1e-12)
delta=r.normal(size=a.shape)
h=delta@u.T
h[:,0]*=np.sign(a@u[0])
np.testing.assert_allclose(norm(delta),norm(h@v.T))
np.testing.assert_allclose((fold(a+1.e-5*delta)-fold(a-1.e-5*delta))/2.e-5,h@v.T,atol=1e-9)
print('Eight choices, risks, coefficients, differential and finite distances verified')
