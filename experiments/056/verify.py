"""Reconstruct sensing and all decisions independently from factual commands."""
from run import *


def close(x,y,tol=3e-7):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol)


def tick(c,x,z,u):
    if c=='Store':return .84*x+.19*u+z
    q=np.rint(6*x+6)
    q=q+2*(z<.5-.045*(q-6)+.22*u)-1
    return (np.minimum(12,np.maximum(0,q))-6)/6


def physical(a,c,r,s):
    eps,eta=noise(s,c,r)
    motors=a['act'][:,-1]
    w=np.repeat(a['W'][None],D,0)
    w[G:]=a['V']
    force=np.einsum('tij,tj->ti',w,motors)
    path=np.empty((D,8,N))
    for t in range(D):
        if t in (0,G):x=np.zeros(N)
        world=process(c,r,t)
        for i in range(8):
            x=tick(world,x,eps[t,i],force[t] if i>=3 else 0)
            path[t,i]=x
    start=np.roll(path[:,-1],1,axis=0)
    start[[0,G]]=0
    close(start[TIMES],a['states'])
    def simulate(ix,act):
        f=np.einsum('tij,tkj->tki',w[ix],act)
        x=start[ix,None]
        means=np.zeros_like(f)
        for i in range(8):
            x=tick(process(c,r,ix[0]),x,eps[ix,i,None],f if i>=3 else 0)
            means+=x/8
        return means@a['H'].T+eta[ix,None]
    for ix in (np.arange(G),np.arange(G,D)):
        close(simulate(ix,a['act'][ix]),a['out'][ix])
    close(simulate(np.full(64,J),a['probeAct'][0]),a['probeOut'][0])
    panel=path.mean(1)@a['H'].T+eta
    close(panel,a['out'][:,-1])
    idx=np.searchsorted([1536,2048,2560,3072],np.arange(D),side='right')
    sensors=sensor_noise(s,c)
    for j in range(2):
        sensors[:,j]+=path@a['views'][idx+j].transpose(0,2,1)
    return path.mean(1),panel,sensors


def aligned(x,y):
    u,_,v=np.linalg.svd(x.T@y)
    return u@v


def check_maps(a,raw):
    m=a['maps']
    init=np.pad(a['basis'][:2],((0,0),(0,1),(0,0)))
    close(m[0],np.stack([init]*3))
    codes=[]
    for b in range(16):
        t=b*256
        k=bank(t)
        pair=raw[t:t+256].transpose(1,0,2)
        x,y=pair-pair.mean(1,keepdims=True)
        sent=np.einsum('ti,kij->tkj',pair[0],m[b,:,0,:-1])+m[b,:,0,-1]
        codes.append(sent)
        if b==15:break
        retired=bank(t+256)!=k
        def whitener(z):
            return np.linalg.inv(np.linalg.cholesky(z.T@z/256+.001*np.eye(z.shape[1]))).T
        # Cholesky whitening gives the same spaces as symmetric whitening.
        wx,wy=whitener(x),whitener(y)
        u,_,v=np.linalg.svd((x@wx).T@(y@wy))
        for i in (0,2):
            if i==0:p,q=wx@u[:,:N],wy@v[:N].T
            else:p,q=[mat@whitener(z@mat) for z,mat in zip([x,y],a['basis'][k:k+2])]
            p=p@aligned(x@p,x@m[b,i,0,:-1])
            q=q@aligned(y@q,x@p)
            for j,mat in enumerate([p,q]):
                if retired and not j:continue
                close(m[b+1,i,j-int(retired)],np.vstack([mat,-pair[j].mean(0)@mat]),1e-8)
        old=sent[:,1]-sent[:,1].mean(0)
        q=np.linalg.lstsq(np.vstack([y,np.sqrt(.256)*np.eye(P)]),np.vstack([old,np.zeros((P,N))]),rcond=None)[0]
        close(m[b+1,1,1-int(retired)],np.vstack([q,-pair[1].mean(0)@q]),1e-8)
        if not retired:close(m[b+1,1,0],m[b+1,0,0] if k==0 else m[b,1,0])
        else:close(m[b+1,:,1],np.repeat(np.pad(a['basis'][k+2],((0,1),(0,0)))[None],3,0))
    z=np.concatenate(codes)
    close(z,a['code'])
    broken=z[:,0].copy()
    for j,t in enumerate([G,2048,2560,3072],1):broken[t:t+512 if j<4 else D]=np.roll(z[t:t+512 if j<4 else D,0],j,1)
    return [*z.transpose(1,0,2),broken]


def hist(x):
    return np.pad(x.T,((0,0),(4,0)))[:,np.arange(len(x))[:,None]+np.arange(4)]


def fits(y,x,hidden=False):
    n,d=y.shape[1],x.shape[1]
    target=y.copy()
    if hidden:target[G:R]=0
    H=hist(target)
    stats=np.zeros((n,6+d,6+d))
    base=np.empty_like(y)
    jac=[]
    for t in range(0,D,32):
        w=np.linalg.solve(stats[:,:-1,:-1]+np.eye(5+d),stats[:,:-1,-1:])[:,:,0]
        jac.append(w[:,5:])
        sl=slice(t,t+32)
        base[sl]=np.einsum('nti,ni->tn',H[:,sl],w[:,1:5])+w[:,0]
        if hidden and G<=t<R:continue
        features=np.concatenate([np.ones((n,32,1)),H[:,sl],np.broadcast_to(x[sl],(n,32,d)),target[sl].T[:,:,None]],2)
        stats=.8*stats+features.swapaxes(1,2)@features
    return base,np.repeat(jac,32,axis=0)


def verify_control(a,codes,panel):
    u=a['act'][:,-1]
    goal=a['goal']*.7
    pred=[]
    for i,x in enumerate(codes+[None]):
        if x is not None:
            base,M=fits(x,u)
            upper,H=fits(panel,x,True)
            idle=upper+np.einsum('tij,tj->ti',H,base)
            j=H@M
            h=np.einsum('tij,tjk->tk',H**2,M**2)
            if i==0:close(a['chosen'],base+np.einsum('tij,tj->ti',M,u),1e-8)
        else:
            prev=np.vstack([np.zeros(P),codes[4][:-1]])
            base,H=fits(panel,np.column_stack([prev,u]),True)
            idle=base+np.einsum('tij,tj->ti',H[:,:,:P],prev)
            j=H[:,:,P:]
            h=(j**2).sum(1)
        def command(g,b,w,pen):
            v=np.einsum('ti,tij->tj',g-b,w)
            return np.where(v>pen/2,1,np.where(v< -pen/2,-1,0))
        np.testing.assert_array_equal(command(goal,idle,j,h),a['act'][:,i])
        np.testing.assert_array_equal(command(SIGNS,idle[J],np.broadcast_to(j[J],(64,N,N)),h[J]),a['probeAct'][0,:,i])
        for k in ([0,7,8,9] if i==0 else [i]):
            close(idle+np.einsum('tij,tj->ti',j,a['act'][:,k]),a['pred'][:,k])
        pred.append(idle+np.einsum('tij,tj->ti',j,u))
    np.testing.assert_array_equal(a['act'][:,9],np.where(a['explore'][:,None],a['random'],a['act'][:,0]))
    assert (a['act'][:,7]==0).all() and (a['act'][:,8]==a['random']).all()
    assert (a['probeAct'][0,:,7]==0).all() and (a['probeAct'][0,:,8]==a['random'][J]).all()
    probes=a['probeAct'][0]
    assert (probes[:,9]==probes[:,0]).all()
    idx=np.flatnonzero((SIGNS==goal[J]).all(1))[0]
    # The final probe column is unperturbed Bridge. Factual exploration is legal at 3328.
    match=[*range(9),8 if a['explore'][J] else 0]
    np.testing.assert_array_equal(probes[idx,match],a['act'][J])
    close(a['probeOut'][0,idx,match],a['out'][J])
    return np.square(np.stack(pred,1)-panel[:,None]).mean(2)


def fast(s,c,a,raw):
    n=P+N
    r=rng(s,c,6)
    a0=skip(r.integers(n-1,size=n),np.arange(n)[:,None])
    a1=skip(r.integers(n-2,size=n),np.column_stack([np.arange(n),a0]))
    draws=np.column_stack([a0,a1]),r.integers(n-3,size=(n,D*8//64))
    x=np.zeros((n,8*D+1))
    x[:P,1:]=raw.reshape(-1,P).T
    x[P:,:-1]=np.repeat(a['act'][:,-1].T,8,axis=1)
    pred=population(x,n,draws)[0][:P]
    message=np.broadcast_to(np.repeat(a['chosen'],8,axis=0),(P,8*D,N))
    delta=correct(x[:P],pred,[message])[:,:,0]
    # Verify the incremental contribution against separate normal equations.
    stats=[np.zeros((P,d,d)) for d in [6,6+N]]
    history=hist(x[:P,1:].T)
    for t in range(0,8*D,32):
        sl=slice(t,t+32)
        v=np.concatenate([np.ones((P,32,1)),history[:,sl]],2)
        target=x[:P,t+1:t+33]-pred[:,sl]
        predictions=[]
        for q,m in enumerate([v,np.concatenate([v,message[:,sl]],2)]):
            g=stats[q]
            coefficients=np.linalg.solve(g[:,:-1,:-1]+np.eye(m.shape[-1]),g[:,:-1,-1:])
            predictions.append((m@coefficients)[:,:,0])
            data=np.concatenate([m,target[:,:,None]],2)
            stats[q]=.8*g+data.swapaxes(1,2)@data
        close(predictions[1]-predictions[0],delta[:,sl],1e-9)
    forecasts=np.stack([pred,pred+delta],2)
    cost=((forecasts-x[:P,1:,None])**2).reshape(P,D,8,2).mean((0,2))
    return cost,forecasts[:,np.array(TIMES)*8].transpose(1,0,2)


def audit(s,c,r):
    a=load(s,c,r)
    assert a['seed']==s and all(np.isfinite(v).all() for v in a.values())
    for k,v in config(s,c).items():np.testing.assert_array_equal(a[k],v)
    if r=='Cross':
        z=load(s,c,'Same')
        for k in ['act','out','pred','chosen','code']:np.testing.assert_array_equal(a[k][:G],z[k][:G])
    level,panel,sensors=physical(a,c,r,s)
    raw=sensors.mean(2)
    codes=check_maps(a,raw)+[raw[:,0],level]
    mse=verify_control(a,codes,panel)
    loss,sample=fast(s,c,a,sensors[:,0])
    np.savez_compressed(BASE/'runs'/f'{s}-{c}-{r}-audit.npz',mse=mse,loss=loss,sample=sample,
                        observed=sensors[TIMES,0,0],last=raw[np.array(TIMES)-1,0],level=level[TIMES])
    print(c,r,s,flush=True)


if __name__=='__main__':
    k=int(sys.argv[1])
    for s in SEEDS:audit(s,CASES[k//2],REGIMES[k%2])
