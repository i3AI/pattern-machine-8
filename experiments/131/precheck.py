from run import *
from copy import deepcopy
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-9)
def verify(i):
    n=cfg(i)[1];s=n//4;d=n*4
    for j in (0,1):
        x,coin,reg=split(i,j);a=x.reshape(-1,s,4);loc=layout(i,j)
        g=rng(i,750+j);H=np.cumprod(np.where(g.random((len(x)+43,s//4))<.02,-1.,1.),axis=0)
        _,side,S=prior.design(i)
        for h,k in enumerate(loc):
            start=1 if h%2 else 44
            noise=-a[1:,k,2:]*a[:-1,k,:2][:,np.arange(2)^side[k]]*S[k]*H[start:start+len(x)-1,h//4,None]
            assert .69<(noise>0).mean()<.71
            eq(reg[4*k:4*k+4],np.array([0,0,1,1])+2*(h%2))
    A=Station(i,np.arange(s));gen=rng(i,2000)
    z=gen.normal(size=(512,d))/3
    A.predict(z)
    B=deepcopy(A);perm=gen.permutation(s);A.move(perm);A.move(np.arange(s))
    for k in vars(B):
        if isinstance(getattr(B,k),np.ndarray):eq(getattr(A,k),getattr(B,k))
    X=gen.normal(size=(512,d))/3
    C=deepcopy(A)
    Y=X.copy();Y[223:]*=-1;eq(C.predict(Y)[0][:224],A.predict(X)[0][:224])
    Q=gen.permutation(s).reshape(-1,4)
    val=proposals(z,perm,Q)
    for j,four in enumerate(Q):
        w=z.reshape(512,s,16)[:,perm[four]]
        for k,b in enumerate((1,2,3)):
            a,c=sorted(set(range(4))-{0,b})
            v=0
            for u,h in ((0,b),(b,0),(a,c),(c,a)):
                for t in (1,2):
                    l=w[t:256,u].T@w[:256-t,h]
                    r=w[256+t:,u].T@w[256:-t,h]
                    v+=(l*r).sum()/(256-t)**2
            eq(v,val[j,k])
    F=Global(d);eq(F.predict(z),0.)
    H=np.vstack((np.zeros((2,d)),z));x=np.concatenate((H[1:-1],H[:-2]),1)
    V=z.T@x/512
    # Right singular subspace and normal equations.
    eq(F.L.T@F.L,np.eye(2));eq(V.T@(V@F.L),F.L@((V@F.L).T@(V@F.L)))
    eq((x@F.L).T@(z-x@F.L@F.R)/512,1e-6*F.R)
    print(n,'generation, quartet costs, reversible migration, chronology and pooled regression checked')
if __name__=='__main__':
    for i in range(3):verify(i)
