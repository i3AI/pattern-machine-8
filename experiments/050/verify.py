"""Audit the complete stream by reconstructing predictions from saved measurements."""
from run import *


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-8,atol=1e-8)


def fit(g,k):
    return np.linalg.solve(np.eye(k)+g[...,:k,:k],g[...,:k,k:])


def outer(a):return a.swapaxes(-1,-2)@a


def replay(seeds,observe=None):
    batch=len(seeds)
    sims=[v for s in seeds for v in [s,s+10000]]
    cfg=[config(s) for s in sims]
    items=[load(s) for s in seeds]
    def stack(k):return np.stack([a[k] for a in items],1)
    def data(k):
        v=stack(k)
        return v.reshape(T,-1,*v.shape[3:])
    driver=stack('driver')
    layout=np.stack([a['layout'] for a in items])
    x=stack('raw')
    for j,a in enumerate(items):
        assert int(a['seed'])==seeds[j]
        wave=cfg[2*j]['driver'][:,0]
        for z in range(4):
            v=wave.copy()*(-1)**z
            if z>=2:v[160:256]*=-1
            check(v,driver[:,j,z])
            check(layout[j,z],cfg[2*j+z//2]['layout'][z%2])
    assert np.isfinite(x).all()
    check(x,physical(sims,driver.reshape(T,-1,2),layout.reshape(-1,2,2,N)).reshape(x.shape))
    cars=x[:,:,:,1]*2+2
    assert np.all((cars>=0)&(cars<=4)&(cars==np.rint(cars)))
    assert np.all(cars.sum(3)==19)
    m=batch*8*N
    g=batch*2
    raw=x.reshape(T,m,64).astype(float)
    idx=np.arange(m)
    addr0=(np.arange(g)//2*96+np.arange(g)%2*12)[:,None]
    teachers=addr0+np.r_[0:12,24:36]
    pupils=teachers+48
    check(np.sort(np.r_[teachers,pupils].ravel()),idx)
    off=idx//N*N
    j=idx[:,None]
    links=data('links').astype(int)
    ranks=np.concatenate([r['ranks'] for r in cfg],1)
    c=np.column_stack([np.vstack([r['first'] for r in cfg]),idx%N])
    scores=np.zeros((m,3))
    private=np.zeros((m,6,6))
    edges=np.zeros((m,3,10,10))
    comb=np.zeros((m,4,4))
    saved={k:data(k) for k in items[0] if k not in ('seed','driver','layout','raw','links')}
    seedchoice=[]
    for s in seeds:
        rng=np.random.default_rng([s,50])
        for _ in CASES:seedchoice.append(rng.permutation(24)>=12)
    seedchoice=np.array(seedchoice)
    ident=np.arange(24)//12
    moments=np.zeros((g,24,37,37))
    sums={k:np.zeros((g,(1 if k in ['Constant','Pool'] else 2),37,37)) for k in [*BANK,'Pool','Constant']}
    regret={k:np.zeros((g,24)) for k in [*BANK,'teachers']}
    last=np.zeros((m,4))
    b=np.zeros(m)
    mass=0.
    history=[np.zeros((g,4))]*2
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
        z=raw[t,:,np.arange(57)[:,None]+np.arange(4)].transpose(2,0,1)
        a=np.concatenate([np.ones((m,57,1)),z],2)
        inp=np.concatenate([np.broadcast_to(a[:,None],(m,3,57,5)),z[addr]],3)
        base=(a@fit(private,5))[...,0]
        ids=[0,1,2,3,4,9]
        corr=(inp@fit(edges,9)-a[:,None]@fit(edges[...,ids,:][...,ids],5))[...,0]
        f=base+(corr.swapaxes(1,2)@fit(comb,3))[...,0]
        check(f[:,Q],saved['fast'][t])
        y=raw[t,:,7:]
        rhs=y-f
        Z=np.concatenate([z,np.ones((m,57,1))],2)
        patch=np.linalg.solve(outer(Z)+np.diag([1,1,1,1,0]),Z.swapaxes(1,2)@rhs[...,None])[:,:4,0]
        check(patch,saved['effect'][t])
        h=np.column_stack([np.ones(g),*history])
        check(h,saved['message'][t])
        history=[patch[teachers[np.arange(g)^1,:12]].mean(1),history[0]]
        active=np.tile((ident==0)|(t>=96),(g,1))
        member=np.where(regret['teachers']==0,seedchoice,regret['teachers']>0)
        check(member,saved['membership'][t])
        selected={k:regret[k]>0 for k in BANK}
        if t==159:fixed=selected['Learned'].copy()
        selected['Told']=np.tile((ident+int(160<=t<256))%2,(g,1))
        selected['Fixed']=fixed if t>=159 else selected['Learned']
        check(np.stack(list(selected.values()),2),saved['choice'][t])
        weights={}
        for k,v in sums.items():
            if k in ('Plain','Constant'):
                weights[k]=fit(v[..., [0,1,2,3,36],:][...,[0,1,2,3,36]],4)[...,0]
            else:
                weights[k]=np.einsum('gi,gbij->gbj',h,fit(v,36).reshape(g,-1,9,4))
        check(np.stack([weights[k] for k in BANK],1),saved['bank'][t])
        ws=np.zeros((g,24,len(METHODS),4))
        ws[:,:,1]=np.einsum('gi,gbij->gbj',h,fit(moments,36).reshape(g,-1,9,4))
        ws[:,:,2]=weights['Pool']
        ws[:,:,3]=weights['Constant']
        for k,u in selected.items():
            pair=weights[{'Told':'Pair12','Fixed':'Learned'}.get(k,k)]
            ws[:,:,METHODS.index(k)]=np.where(u[:,:,None],pair[:,1:2],pair[:,:1])
        ws*=active[:,:,None,None]
        check(ws[:,:,1:],saved['beta'][t])
        X=z-last[:,None]
        bias=b/(1+mass)
        check(bias[pupils]*active,saved['offset'][t])
        pred=f[pupils][:,:,None]+ws@X[pupils].swapaxes(-1,-2)
        pred[:,:,1:]+=(bias[pupils]*active)[:,:,None,None]
        check(pred[:,:,:,Q],saved['examples'][t])
        if observe:observe(t,pred,h,last[pupils])
        err=y[pupils][:,:,None]-pred
        stats=np.stack([v for q in (err[...,:8],err[...,8:]) for v in (q.sum(-1),np.square(q).sum(-1))],3)
        check(stats,saved['sums'][t])
        target=rhs-bias[:,None]
        for k,v in regret.items():
            who=teachers if k=='teachers' else pupils
            w=weights['Learned' if k=='teachers' else k]
            costs=np.square(target[who][:,:,None]-w[:,None]@X[who].swapaxes(-1,-2)).mean(-1)
            regret[k]=.8*v+(costs[:,:,0]-costs[:,:,1])*(1 if k=='teachers' else active)
        def stats_for(who):
            obs=(X[who][:,:,:,None,:]*h[:,None,None,:,None]).reshape(g,24,57,36)
            return outer(np.concatenate([obs,target[who][...,None]],3))
        moments=.98*moments+stats_for(pupils)*active[:,:,None,None]
        updates=stats_for(teachers)
        for k,v in sums.items():
            label={'Learned':member,'Random':seedchoice}.get(k,ident)
            v*=.98
            for branch in range(v.shape[1]):
                use=np.broadcast_to(label==branch,(g,24)).copy()
                if k in ('Pool','Constant'):use[:]=True
                if k in ('Pair1','Pair4'):use[:,np.arange(24)%12>=int(k[-1])]=False
                v[:,branch]+=np.einsum('gn,gnij->gij',use.astype(float),updates)/np.maximum(use.sum(1),1)[:,None,None]
        b=.98*b+rhs.mean(1)
        mass=.98*mass+1
        last=z.mean(1)
        private=.8*private+outer(np.concatenate([a,y[:,:,None]],2))
        edges=.8*edges+outer(np.concatenate([inp,np.broadcast_to(y[:,None,:,None],(m,3,57,1))],3))
        comb=.8*comb+outer(np.concatenate([corr,(y-base)[:,None]],1).swapaxes(1,2))
        scores=(.95*scores+(corr*(2*(y-base)[:,None]-corr)).mean(2))*.5


if __name__=='__main__':
    for j in (range(0,20,4) if len(sys.argv)==1 else [int(sys.argv[1])]):
        replay(SEEDS[j:j+4])
        print(j,'checked',flush=True)
