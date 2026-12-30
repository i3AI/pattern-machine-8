from score import *
def deletion(i):
    x,kind=world(i)
    n=len(kind);t=cut(i)//32
    b=np.concatenate([np.arange(t[j],t[j]+62) for j in (2,4,6)])
    with np.load(path(i)) as f:
        ids=f['order'][b,:n];g=f['strength'][0,b,:n]
        log=f['offers'];W=log[b,:n];nextW=log[b+1,:n]
        diff=log[b[:,None],ids]-W
        trial=f['trial'][b,:n]
    def sample(bl):
        at=bl[:,None]*32+np.arange(32)
        data=[x[at+j].reshape(len(b),32,n,4) for j in (0,-1,1)]
        return np.concatenate([*data[:2],np.ones((len(b),32,n,1))],axis=3),data[2]
    def forecast(X,M):return np.einsum('btli,blji->btlj',X,M)
    step=g[:,:,None,None]*diff
    h,y=sample(b)
    f=forecast(h,W)
    fit=((y-f)**2-(y-forecast(h,W+step))**2).mean((1,3))
    assert fit.min()>-1e-10
    np.testing.assert_allclose(fit,(2*g*trial[:,:,0]-g**2*trial[:,:,1])/128,atol=1e-10)
    k,z=sample(b+1)
    err=z-forecast(k,nextW-step)
    d=forecast(k,step)
    saved=(err**2-(z-forecast(k,nextW))**2).mean((1,3))
    linear=2*(err*d).mean((1,3));cost=(d*d).mean((1,3))
    np.testing.assert_allclose(saved,linear-cost,atol=1e-10)
    yes=(kind[ids]==2)==(kind==2)
    return [[v[m].mean() for v in (fit,linear,cost,saved)] for m in (yes,~yes,np.ones_like(yes))]
D={}
for u,n in enumerate(WIDTHS):
    r=np.array([deletion(i) for i in range(u,36,3)])
    D[n]={k:[stat(v) for v in r[:,j].T] for j,k in enumerate(['Same','Other','All'])}
    for k,r0 in D[n].items():print(n,k,*['%.6f[%.6f,%.6f]'%(v['mean'],v['lo'],v['hi']) for v in r0],flush=True)
(BASE/'diagnosis.json').write_text(json.dumps(D,separators=(',',':'),allow_nan=False)+'\n')
