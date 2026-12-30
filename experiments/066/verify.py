"""Independent reconstruction from primitive draws and archived motor trajectories."""
from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=2e-9,rtol=2e-9)
class Fit:
    def __init__(self,p,d,k=2):
        self.g=np.zeros((k,p+1,p+1));self.h=np.zeros((k,p+1,d));self.w=self.h.copy()
    def learn(self,x,y):
        x=np.concatenate((np.ones_like(x[...,:1]),x),axis=-1)
        self.g=.9*self.g+x.swapaxes(1,2)@x
        self.h=.9*self.h+x.swapaxes(1,2)@y
        chol=np.linalg.cholesky(self.g+np.eye(x.shape[-1]))
        self.w=np.linalg.solve(chol.swapaxes(1,2),np.linalg.solve(chol,self.h))
def verify(s,d,c):
    a=draw(s,d)
    r=load(s,d,c)
    assert (s,d,c)==(r['seed'],r['d'],r['c'])
    u=r['cmd']
    check(u[:G],np.repeat(a['random'][:G,None],9,axis=1))
    assert np.all(u[G:,8]==0)
    z=np.zeros((N+1,9,d))
    for t in range(N):
        z[t+1]=u[t]+a['eps'][t]+(.9*z[t] if c=='Drift' else 1.45*z[t]-.72*z[t-1])
    m,q=a['maps']
    check(q@q.T,np.eye(d))
    check(q@m.T+m@q.T,np.zeros((d,d)))
    x=z@m
    x[L:H]=z[L:H]@q
    x+=a['nx'][:,None]
    y=z@a['p']+a['ny'][:,None]
    tests=a['test']@m
    tests[L:H]=a['test'][L:H]@q
    tests+=a['nt']
    target=a['test']@a['p']
    check(tests[TICKS],r['test']);check(target[TICKS],r['target'])
    check(x[TICKS],r['x']);check(y[TICKS],r['y'])
    cost=np.mean((y[1:]-a['goal'][:,None])**2,2)+.05*np.mean(u**2,2)
    check(cost,r['loss'][:,:,0])
    lower=[Fit(n*d,d) for n in (4,1,1)]
    upper=Fit(d,d,9)
    b=np.zeros((9,d,d))
    lagx=np.roll(x,1,0);lagx[0]=0
    lagu=np.roll(u,1,0);lagu[0]=0
    for t in range(0,N,B):
        j=slice(t,t+B)
        b[7]=q if L<=t<H else m
        w=upper.w[:,1:]
        code=np.einsum('tmi,mji->tmj',x[j],b)
        read=lambda v:upper.w[:,0]+np.einsum('tmj,mji->tmi',v,w)
        p=read(code)
        common=read(np.einsum('ti,mji->tmj',tests[j],b))
        if t>=G:
            err=np.einsum('tmi,mji->tmj',a['goal'][j,None]-p,w)
            pred=np.maximum(-.45,np.minimum(.45,.45*err))
            pred[:,3:6]+=a['random'][j,None]
            check(pred,u[j])
        check(np.mean((common-target[j,None])**2,2),r['loss'][j,:,1])
        check(np.mean((p-y[j])**2,2),r['loss'][j,:,3])
        check(np.sum((b-b[7])**2,(1,2))/d,r['loss'][t,:,2])
        assert np.all(r['loss'][j,:,2]==r['loss'][t,:,2])
        for k in np.flatnonzero((TICKS>=t)&(TICKS<t+B)):
            check(b,r['effect'][k])
            check(p[TICKS[k]-t],r['pred'][k]);check(common[TICKS[k]-t],r['common'][k])
        if t<G:
            labels=y[j].copy();labels[:,8]=0
            upper.learn(code.swapaxes(0,1),labels.swapaxes(0,1))
        for i,fit in enumerate(lower):
            src=np.concatenate((x[j],lagx[j],lagu[j],u[j]),2) if i==0 else u[j]
            dst=x[t+1:t+B+1].copy()
            if i==1:dst-=x[j]
            ix=[i,i+3]
            fit.learn(src[:,ix].swapaxes(0,1),dst[:,ix].swapaxes(0,1))
            b[ix]=fit.w[:,-d:]
        if t<G:b[6]=b[0]
    check(upper.w,r['reader'])
if __name__=='__main__':
    d,c=JOBS[int(sys.argv[1])]
    for s in SEEDS:verify(s,d,c)
    print(c,d,'verified',flush=True)
