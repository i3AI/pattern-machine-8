"""Audit the complete stream by reconstructing predictions from saved measurements."""
from run import *


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-8,atol=1e-8)


def fit(g,k):
    return np.linalg.solve(np.eye(k)+g[...,:k,:k],g[...,:k,k:])


def outer(a):return a.swapaxes(-1,-2)@a


def replay(seeds,observe=None):
    batch=len(seeds)
    cfg=[config(s) for s in seeds]
    items=[load(s) for s in seeds]
    def stack(k):return np.stack([a[k] for a in items],1)
    def data(k):
        v=stack(k)
        return v.reshape(T,-1,*v.shape[3:])
    driver=stack('driver')
    layout=np.stack([a['layout'] for a in items])
    x=stack('raw')
    for j,(r,a) in enumerate(zip(cfg,items)):
        assert int(a['seed'])==seeds[j]
        check(r['driver'],driver[:,j])
        check(r['layout'],layout[j])
        check(np.sort(layout[j],axis=-1),np.tile(np.arange(N),(2,2,1)))
    assert np.isfinite(x).all()
    assert not np.array_equal(driver[:,:,0],driver[:,:,1])
    check(x,physical(seeds,driver,layout))
    cars=x[:,:,:,1]*2+2
    assert np.all((cars>=0)&(cars<=4)&(cars==np.rint(cars)))
    assert np.all(cars.sum(3)==19)
    m=batch*4*N
    n=m//2
    raw=x.reshape(T,m,64).astype(float)
    idx=np.arange(m)
    current=idx.reshape(batch,2,2,N)[:,0].ravel()
    opposite=current.reshape(batch,2,N)[:,::-1].ravel()
    home=current[:,None]//N*N+np.arange(N)
    remote=opposite[:,None]//N*N+np.arange(N)
    assert ((remote+24)//24%2==1).all()
    assert np.all((remote//12%2)!=((current//12%2)[:,None]))
    source=current//48
    off=idx//N*N
    j=idx[:,None]
    links=data('links').astype(int)
    ranks=np.concatenate([r['ranks'] for r in cfg],1)
    c=np.column_stack([np.vstack([r['first'] for r in cfg]),idx%N])
    scores=np.zeros((m,3))
    private=np.zeros((m,6,6))
    edges=np.zeros((m,3,10,10))
    comb=np.zeros((m,4,4))
    saved={k:data(k) for k in ['fast','trust','effect','rawfit','sums','examples','offset','beta']}
    slow={}
    signals=[np.zeros((m,4))]*2
    observed=[np.zeros((m,4))]*2
    direct={}
    last=np.zeros((n,4))
    b=np.zeros(n)
    mass=0.
    for t in range(T):
        if t%2==0:
            if t:
                order=np.argsort(-scores,axis=1,kind='stable')[:,:2]
                for v in (c,scores,edges):
                    v[:,:2]=v[j,order]
                    v[:,2]=0
            ok=np.ones((m,N),bool)
            ok[idx,idx%N]=False
            ok[j,c[:,:2]]=False
            opts=[]
            for rank in ranks[t//2].T:
                a=np.where(ok)[1].reshape(m,-1)[idx,rank]
                opts.append(a)
                ok[idx,a]=False
            opts=np.stack(opts,1)
            c[:,2]=links[t,:,2]
            assert np.all((opts==c[:,2:]).any(1))
            if not t:check(c[:,2],opts[:,0])
            else:
                prev=raw[t-1,:,-32:]
                choices=prev[off[:,None]+opts]
                sim=np.zeros((m,8))
                for lag in range(-4,5):
                    ix=np.arange(max(0,-lag),min(32,32-lag))
                    left=prev[:,ix+lag]
                    right=choices[:,:,ix]
                    left-=left.mean(1,keepdims=True)
                    right-=right.mean(2,keepdims=True)
                    denom=np.linalg.norm(left,axis=1)[:,None]*np.linalg.norm(right,axis=2)
                    sim=np.maximum(sim,abs(np.divide(np.einsum('mi,mki->mk',left,right),denom,out=np.zeros_like(denom),where=denom>0)))
                check(sim[opts==c[:,2:]],sim.max(1))
        check(c,links[t])
        addr=off[:,None]+c
        p=np.column_stack(signals)
        # The route changes at send time. Each history element has its own sender.
        routed=np.column_stack([signals[l][remote+int(160<=t-l<256)*24].mean(1) for l in range(2)])
        rawroute=np.column_stack([observed[l][remote+int(160<=t-l<256)*24].mean(1) for l in range(2)])
        contexts=dict(Effect=routed,Home=p[home].mean(1),Raw=rawroute,Broken=p[remote+24].mean(1),Local=np.zeros((n,0)))
        contexts['Joint']=np.column_stack([contexts['Home'],routed])
        inputs={k:np.column_stack([np.ones(n),v]) for k,v in contexts.items()}
        coefs=np.zeros((n,len(METHODS),4))
        offsets=np.tile((b/(1+mass))[:,None],(1,len(METHODS)))
        offsets[:,0]=0
        if t==0:
            slow=np.zeros((n,13,13))
            direct['Scalar']=np.zeros((n,2,2))
        across=(inputs['Effect'][:,None]@fit(slow,9))[:,0]
        scalar=fit(direct['Scalar'],1)[:,0,0]
        check(scalar,saved['trust'][t])
        coefs[:,1]=across
        coefs[:,2]=across*scalar[:,None]
        features=dict(inputs,Matrix=across)
        for k,h in features.items():
            width=h.shape[1]
            if t==0:direct[k]=np.zeros((n,4*width+1,4*width+1))
            w=fit(direct[k],4*width).reshape(n,width,4)
            if k=='Effect' and t==160:
                frozen=w.copy()
                frozen_bias=offsets[:,1].copy()
            coefs[:,METHODS.index(k)]=(h[:,None]@w)[:,0]
        if t>=160:
            coefs[:,-1]=(inputs['Effect'][:,None]@frozen)[:,0]
            offsets[:,-1]=frozen_bias
        else:offsets[:,-1]=0
        check(coefs[:,1:],saved['beta'][t])
        check(offsets[:,[1,-1]],saved['offset'][t])
        z=raw[t,:,np.arange(57)[:,None]+np.arange(4)].transpose(2,0,1)
        a=np.concatenate([np.ones((m,57,1)),z],2)
        inp=np.concatenate([np.broadcast_to(a[:,None],(m,3,57,5)),z[addr]],3)
        base=(a@fit(private,5))[...,0]
        ids=[0,1,2,3,4,9]
        corr=(inp@fit(edges,9)-a[:,None]@fit(edges[...,ids,:][...,ids],5))[...,0]
        f=base+(corr.swapaxes(1,2)@fit(comb,3))[...,0]
        check(f[:,Q],saved['fast'][t])
        pred=f[current,None]+offsets[:,:,None]+np.einsum('nmd,ntd->nmt',coefs,z[current]-last[:,None])
        if observe is not None:observe(t,pred,inputs,last)
        check(pred[:,:,Q],saved['examples'][t])
        y=raw[t,:,7:]
        err=y[current,None]-pred
        sums=np.stack([v for h in (err[:,:,:8],err[:,:,8:]) for v in (h.sum(2),np.square(h).sum(2))],2)
        check(sums,saved['sums'][t])
        # Fit via a free intercept by augmenting the normal equations.
        rhs=np.stack([y-f,y],axis=2)
        X=np.concatenate([z,np.ones((m,57,1))],2)
        patch=np.linalg.solve(outer(X)+np.diag([1,1,1,1,0]),X.swapaxes(1,2)@rhs)[:,:4]
        check(patch[:,:,0],saved['effect'][t])
        check(patch[:,:,1],saved['rawfit'][t])
        signals=[patch[:,:,0],signals[0]]
        observed=[patch[:,:,1],observed[0]]
        row=np.column_stack([inputs['Effect'],patch[current,:,0]])
        slow=.98*slow+row[:,:,None]*row[:,None,:]
        X=z[current]-last[:,None]
        wanted=rhs[current,:,0]-offsets[:,1:2]
        for k,g in direct.items():
            if k=='Scalar':obs=X@across[...,None]
            else:
                obs=(X[:,:,None,:]*features[k][:,None,:,None]).reshape(n,57,-1)
            samples=np.concatenate([obs,wanted[...,None]],2)
            direct[k]=.98*g+outer(samples)
        b=.98*b+rhs[current,:,0].mean(1)
        mass=.98*mass+1
        last=z[current].mean(1)
        private=.8*private+outer(np.concatenate([a,y[:,:,None]],2))
        edges=.8*edges+outer(np.concatenate([inp,np.broadcast_to(y[:,None,:,None],(m,3,57,1))],3))
        comb=.8*comb+outer(np.concatenate([corr,(y-base)[:,None]],1).swapaxes(1,2))
        scores=(.95*scores+(corr*(2*(y-base)[:,None]-corr)).mean(2))*.5


if __name__=='__main__':
    for j in (range(0,20,4) if len(sys.argv)==1 else [int(sys.argv[1])]):
        replay(SEEDS[j:j+4])
        print(j,'checked',flush=True)
