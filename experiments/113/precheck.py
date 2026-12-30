from run import *
def check(i):
    n=cfg(i)[1];g=rng(i,99);c=cut(i)
    x,start,pairs=world(i)
    for j in (0,2,4):
        t=x[L*c[j]:L*c[j+1]];h=rng(i,j)
        np.testing.assert_array_equal(t[:2],h.choice([-1.,1.],(2,n)))
        f=np.where(h.random(t[2:].shape)<.1,-1.,1.)
        np.testing.assert_array_equal(t[2:],np.roll(t[:-2],1 if j!=2 else -1,axis=1)*rng(i,20).choice([-1.,1.],n)*f)
    v=g.normal(size=(65,n));d=np.zeros_like(v);a,b=pairs[0,0]
    d[1:64,a]=v[1:64,b]-v[1:64,a];d[:,b]=-d[:,a]
    p,r=meet(v,start.copy())
    score=(d[1:]*p).sum()+(d[:-1]*r).sum()
    eps=1.e-6
    def ev(h):
        u=v+h*d
        y=meet(u,start.copy())[0]
        return y,((u[1:]-.5*y)*y).sum()
    plus,hi=ev(eps);minus,lo=ev(-eps)
    np.testing.assert_allclose((hi-lo)/(2*eps),score,rtol=1.e-6,atol=1.e-7)
    alt,total=ev(1)
    diff=alt-p
    correction=((v[1:]-p)*(diff-(plus-minus)/(2*eps))+d[1:]*diff-.5*diff**2).sum()
    np.testing.assert_allclose(total-ev(0)[1],score+correction,atol=1.e-6)
    np.testing.assert_allclose(total-ev(0)[1],.5*(((v[1:]-p)**2).sum()-((v[1:]+d[1:]-alt)**2).sum()),atol=1.e-8)
    # A later reading cannot alter forecasts already issued.
    u=x[:L+1].copy();base=meet(u,start.copy())[0]
    u[241:]*=-1
    np.testing.assert_array_equal(base[:241],meet(u,start.copy())[0][:241])
    import importlib.util
    spec=importlib.util.spec_from_file_location('legacy',BASE.parent/'112'/'run.py')
    orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
    u=g.normal(size=(513,n));st=start.copy();p0,r0=orig.meet(u,st)
    for m in range(4):
        s=start.copy();pu,ru=meet(u,s,m)
        np.testing.assert_array_equal(s,st);np.testing.assert_array_equal(pu,p0)
        if m==1:
            np.testing.assert_array_equal(r0,ru)
            np.testing.assert_array_equal(votes(u,pu,ru,pairs[0],m),orig.votes(u,p0,r0,pairs[0],0))
        seed=[u[1:],u[1:]-pu,pu,np.roll(u[1:].reshape(8,64,n),31,axis=1).reshape(512,n)][m]
        np.testing.assert_array_equal(ru,meet(u,start.copy(),seed=seed)[1])
    seed=g.normal(size=(64,n));eps=1e-6
    _,rv=meet(v,start.copy(),seed=seed)
    np.testing.assert_allclose((rv*d[:-1]).sum(),((plus-minus)*seed).sum()/(2*eps),atol=1.e-7)
    print(n,'112 equivalence, arbitrary seed transpose, shifts,','generator, score, finite swap and chronology verified')
if __name__=='__main__':
    for i in [0,1]:check(i)
