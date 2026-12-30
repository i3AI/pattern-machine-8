"""Independent branch reconstruction and blockwise normal-equation checks."""
from run import *


def check(x,y):
    np.testing.assert_allclose(x,y,atol=2e-8,rtol=1e-9)


def refit(x,y,stop):
    # Accumulate cross products separately. Cholesky solve on the input covariance.
    design=np.column_stack([np.ones(D),x]).reshape(D//B,B,-1)
    yy=y.reshape(D//B,B,-1)
    gram=design.transpose(0,2,1)@design
    xy=design.transpose(0,2,1)@yy
    eye=np.eye(design.shape[2])
    xx=0
    xy0=0
    for b,a in enumerate(design):
        if b<=stop//B:
            l=np.linalg.cholesky(xx+eye)
            w=np.linalg.solve(l.T,np.linalg.solve(l,xy0+np.zeros_like(xy[b])))
        yield a@w,w
        if b<stop//B:
            xx=.9*xx+gram[b]
            xy0=.9*xy0+xy[b]


def project(x,p,n):
    a,b=x[:-1]-x[:-1].mean(0),x[1:]-x[1:].mean(0)
    def white(v):
        return np.linalg.inv(np.linalg.cholesky(v.T@v/len(v)+np.eye(v.shape[1])*.001)).T
    wa,wb=white(a),white(b)
    u,_,_=np.linalg.svd((a@wa).T@(b@wb),full_matrices=False)
    q=wa@u[:,:n]
    u,_,v=np.linalg.svd((a@q).T@(a@p))
    return x[:-1].mean(0),q@u@v


def simulate(c,s,cmd,W,eps):
    level=s if c=='Store' else np.rint(s*6)+6
    drive=np.einsum('...j,ij->...i',cmd,W)
    mean=0
    for t in range(8):
        force=drive if t>2 else 0
        if c=='Store':
            level=level*.84+force*.19+eps[...,t,:]
            mean=mean+level/8
        else:
            up=eps[...,t,:] < .5-.045*(level-6)+.22*force
            level=np.clip(level+up*2-1,0,12)
            mean=mean+(level-6)/48
    return (level if c=='Store' else (level-6)/6),mean


def audit(seed,c,n):
    W,H,u,g,eps,eta,banks,d,e,p=inputs(seed,c,n)
    for w,m in [(W,[.75,1]),(H,[.45,.65])]:
        check(np.sort(abs(w),axis=1)[:,-2:],np.tile(m,(n,1)))
        assert (np.count_nonzero(w,axis=0)==2).all()
    s=np.zeros((D+1,n))
    z=np.empty((D,n))
    for t in range(D):
        s[t+1],z[t]=simulate(c,s[t],u[t],W,eps[t])
        if t:d[t]=np.sqrt(.0975)*d[t]+.95*d[t-1]
    panel=z@H.T+eta
    def prior(a,k=1):return np.pad(a,((k,0),(0,0)))[:D]
    history=np.column_stack([prior(u,k) for k in range(1,5)])
    for r in REGIMES:
        a=load(seed,c,n,r)
        for k,v in dict(seed=seed,W=W,H=H,cmd=u,goal=g,banks=banks,panel=panel,prevLevel=prior(z)[TIMES],
                        history=history[TIMES].reshape(-1,4,n)).items():check(a[k],v)
        x=z@banks[0,:n]+d@banks[0,n:]+e
        if r=='Swap':
            x[G:]=z[G:]@banks[1,:n]+d[G:]@banks[1,n:]+e[G:]
            other=run(seed,c,n,r,True)
            for key in a:np.testing.assert_array_equal(a[key],other[key])
        check(a['previous'],prior(x)[TIMES])
        wrong=u.reshape(-1,B,n)[:,list(range(1,B))+[0]].reshape(D,n)
        paths=[]
        for target,stop in [(u,D),(wrong,D),(u,G)]:
            paths.append(prior(np.concatenate([v for v,w in refit(x,target,stop)])))
        q=p.copy()
        passive=np.empty_like(z)
        for t in range(0,D,512):
            if t:mu,q=project(x[t-512:t],q,n)
            else:mu=0
            passive[t:t+512]=(x[t:t+512]-mu)@q
        paths.append(prior(passive))
        check(a['messages'],np.stack(paths,1)[TIMES])
        paths.extend([prior(x),x[:,:0],prior(z)])
        pred=np.empty((D,K,n))
        alt=np.empty_like(pred)
        act=np.zeros_like(pred)
        act[:,9]=u
        for k,v in enumerate(paths):
            f=np.column_stack([v,history,u])
            for b,(y,w) in enumerate(refit(f,panel,G)):
                j=slice(b*B,b*B+B)
                for i in ([0,7,8,9] if k==0 else [k]):
                    base=y-u[j]@w[-n:]
                    if i==7:base-=v[j]@w[1:1+n]
                    if i<8:
                        diff=base-.7*g[j]
                        linear=2*diff@w[-n:].T
                        quad=(w[-n:]**2).sum(1)
                        act[j,i]=np.argmin(np.stack([linear*0,quad+linear,quad-linear]),axis=0)
                        act[j,i][act[j,i]==2]=-1
                    pred[j,i]=base+u[j]@w[-n:]
                    alt[j,i]=base+act[j,i]@w[-n:]
        np.testing.assert_array_equal(act,a['act'])
        check(a['pred'],pred[TIMES])
        check(a['alt'],alt[TIMES])
        _,means=simulate(c,s[:-1,None],act,W,eps[:,None])
        out=means@H.T+eta[:,None]
        check(a['out'],out[TIMES])
        check(out[:,9],panel)
        check(a['cost'],np.square(out-.7*g[:,None]).mean(-1))
        check(a['forecast'],np.square(pred-panel[:,None]).mean(-1))
        if r=='Swap':
            neps=-eps[G:] if c=='Store' else 1-eps[G:]
            end,twin=simulate(c,-s[G:-1,None],act[G:],-W,neps[:,None])
            check(end[:,9],-s[G+1:])
            check(twin[:,9]@(-banks[1,:n])+d[G:]@banks[1,n:]+e[G:],x[G:])
            target=twin@H.T-eta[G:,None]
            check(target,-out[G:])
            check(a['twinForecast'][G:],np.square(pred[G:]-target[:,9:]).mean(-1))
            check(a['twinCost'][G:],np.square(target-.7*g[G:,None]).mean(-1))
            for key in ['forecast','cost','act']:
                check(a[key][:G+1],stable[key][:G+1])
                check(a[key][:,5],stable[key][:,5])
        else:stable=a


if __name__=='__main__':
    i=int(sys.argv[1])
    c,n=CASES[i//2],WIDTHS[i%2]
    for seed in SEEDS:audit(seed,c,n)
    print(c,n,'20 matched pairs passed')
