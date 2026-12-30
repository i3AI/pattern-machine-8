from run import *
def test():
    # Exact population check on each true first process at several saved maps.
    for i in range(36):
        k,n=cfg(i);h=n//2;v=load(i)['maps'][1]
        g=rng(i,20);a=g.uniform(np.pi/6,np.pi/3,n-2)*g.choice([-1,1],n-2)
        b=a+np.pi/3*rng(i,30).choice([-1,1],n-2)
        X=basis(a)[-2:];Y=basis(b)[-2:]
        C=.8*(np.outer(Y[1],X[0])-np.outer(Y[0],X[1]))
        for epoch in [0,16,48,63]:
            for j,(source,dest,T) in enumerate([(X,Y,C),(Y,X,C.T)]):
                w=v[epoch,:-2,3+j];t=v[epoch,:-2,4-j]
                W=basis(t)[-2:];total=W.sum(0)
                P=np.eye(n)
                for sl in layers(n):
                    s=range(len(P)//2)
                    # Structural support from indices, independent of zero coefficients.
                    outside=total*(1-np.repeat(np.eye(len(s)),n//len(s),axis=1))
                    variance=(outside**2).sum(1)
                    assert variance.min()>=1-1.e-10 and variance.max()<=2+1.e-10
                    z=((outside@T)@P.T).reshape(len(s),len(s),2)
                    observed=z[np.arange(len(s)),np.arange(len(s))]
                    expect=[]
                    for side in (0,1):
                        remote=1-side
                        mult=.8*(-1)**(side+j)*np.dot(W[remote],dest[remote])
                        expect.append(mult*(P@source[side]).reshape(-1,2))
                    np.testing.assert_allclose(observed,sum(expect),atol=1.e-12,rtol=1.e-12)
                    P=P[::2]*np.cos(w[sl,None])+P[1::2]*np.sin(w[sl,None])
    print('Exploratory exterior factorization and noise bound verified, 36 jobs')
if __name__=='__main__':test()
