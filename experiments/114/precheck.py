from run import *
def close(a,b,tol=1.e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)
def independent(inputs,w,remove=False):
    n=len(w)
    a=basis(w[:-2,3]);v=np.eye(n);parts=[]
    for sl in layers(n):
        theta=w[sl,3,None]
        parts.append(w[sl,:1]*v[::2]+w[sl,1:2]*v[1::2])
        v=np.cos(theta)*v[::2]+np.sin(theta)*v[1::2]
    r=w[-2:,:2].copy()
    if remove:r[0,1]=r[1,0]=0
    g=np.concatenate(parts+[r@v])
    return inputs@g.T+w[:,2],a
def check(i):
    n=cfg(i)[1];g=rng(i,114)
    w=g.normal(size=(n,4))*.5;u=g.normal(size=(B+1,n));true=np.zeros((1,n))
    p,q,_,cost,worst,grad=tree(u,w,true,0,True)
    z,a=independent(u[:-1],w)
    close(a@a.T,np.eye(n));close(p,z@a)
    close(q,independent(u[:-1],w,True)[0]@a)
    close(cost[0],((u[1:]@a.T-z)**2).sum(0))
    close(a[-2:,:n//2][0],directions(w[None,:-2,3])[0,0])
    close(a[-1,n//2:],directions(w[None,:-2,3])[0,1])
    for m in range(3):
        direction=g.normal(size=w.shape)/np.sqrt(n)
        if m:direction[:,:3]=0
        def f(h):
            new,b=independent(u[:-1],w+h*direction)
            return -.5*np.sum((u[1:]@(a if m==2 else b).T-(z if m==1 else new))**2)/B
        delta=1.e-5
        estimate=(f(delta)-f(-delta))/(2*delta)
        exact=(direction*tree(u,w,true,m,True)[5][0]).sum()
        close(exact,estimate,2.e-7)
    v=u.copy();v[19:]*=-1
    close(tree(v,w,true,0)[0][:19],p[:19])
    print(n,'gradients, identity, decoding and chronology passed')
if __name__=='__main__':
    for i in range(3):check(i)
