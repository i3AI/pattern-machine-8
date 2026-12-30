"""Independent causal reconstruction. No saved predictions are inputs to the audit."""
from run import *
from pm8.contact import fit


def close(x,y,tol=2e-7):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol)


def update(g,x,y):
    z=np.concatenate((x,y[...,None]),axis=-1)
    return g*.8+z.swapaxes(-2,-1)@z


def physical(c,start,eps,w,u):
    drive=np.einsum('tij,tkj->tki',w,u)
    x=start[:,None]
    value=np.zeros_like(drive)
    for i in range(8):
        z=eps[:,i,None]
        f=drive if i>=3 else 0.
        if c=='Store':x=.84*x+.19*f+z
        else:
            q=np.rint(x*6+6)
            q=q+2*(z<.5-.045*(q-6)+.22*f)-1
            x=(np.maximum(0,np.minimum(12,q))-6)/6
        value+=x/8
    return value


def actual(c,w,eps,actions):
    v=np.zeros(N)
    path=np.empty((D,8,N))
    forcing=np.einsum('tij,tj->ti',w,actions)
    for t in range(D):
        for j in range(8):
            u=forcing[t] if j>=3 else 0.
            if c=='Store':v=.84*v+.19*u+eps[t,j]
            else:
                q=np.rint(6*v+6)
                q+=(eps[t,j]<.5-.045*(q-6)+.22*u)*2-1
                v=(np.minimum(12,np.maximum(0,q))-6)/6
            path[t,j]=v
    return path


def hist(x,lag=0):
    return np.pad(x.T,((0,0),(3+lag,0)))[:,np.arange(D)[:,None]+np.arange(4)]


def local_fit(a,c,key,h,y,k):
    """Rebuild private, joint and combining fits and emit affine maps at each issue."""
    n=N
    m=len(h)
    first,ranks=draw(int(a['seed']),c,n,k)
    p=np.column_stack([first[:n],np.zeros(n,int)])
    row=np.arange(n)[:,None]
    score=np.zeros((n,3))
    local=np.zeros((n,6,6))
    joint=np.zeros((n,3,10,10))
    mix=np.zeros((n,4,4))
    weights=np.zeros((D//32,n,5+4*m))
    clock=0
    for b in range(D//32):
        t=32*b
        pause=k!=1 and G<=t<R
        if clock%2==0 and (k==1 or t<=G or t>R):
            if clock:
                order=np.argsort(-score,axis=1,kind='stable')[:,:2]
                for u in (p,score,joint):
                    u[:,:2]=u[row,order]
                    u[:,2]=0
            available=np.ones((n,m),bool)
            available[row,p[:,:2]]=False
            np.fill_diagonal(available,False)
            p[:,2]=np.where(available)[1].reshape(n,-1)[np.arange(n),ranks[:n,clock//2]]
        np.testing.assert_array_equal(p,a[key][b])
        sub=[0,1,2,3,4,9]
        w=fit(joint)
        w[:,:,:5]-=fit(joint[:,:,sub][:,:,:,sub])
        reader=fit(mix)
        combined=w*reader[:,:,None]
        close(combined[:,:,8]*(p>=n),a[key+'J'][b],1e-10)
        weights[b,:,:5]=fit(local)+combined[:,:,:5].sum(1)
        weights[b,:,5:].reshape(n,m,4)[row,p]=combined[:,:,5:]
        if pause:continue
        ix=t+np.arange(32)
        own=np.concatenate([np.ones((n,32,1)),h[:n,ix]],2)
        inputs=np.concatenate([np.broadcast_to(own[:,None],(n,3,32,5)),h[p[:,:,None],ix]],3)
        private=np.einsum('bti,bi->bt',own,fit(local))
        delta=np.einsum('brti,bri->brt',inputs,w)
        target=y[ix].T
        local=update(local,own,target)
        joint=update(joint,inputs,np.broadcast_to(target[:,None],delta.shape))
        mix=update(mix,delta.swapaxes(1,2),target-private)
        error=target-private
        score=.5*(.95*score+(error[:,None]**2-(error[:,None]-delta)**2).mean(2))
        clock+=1
    return weights


def affine_map(weights,h,wrong=False):
    m=len(h)
    f=weights[:,:,:5]
    g=weights[:,:,5:].reshape(-1,N,m,4)
    if wrong:
        g=g.copy()
        g[:,:,N:2*N]=np.roll(g[:,:,N:2*N],1,axis=2)
    x=h.copy()
    x[N:,:,-1]=0
    x=x.reshape(m,-1,32,4)
    b=np.einsum('bni,nbti->btn',f[:,:,1:],x[:N])+f[:,None,:,0]+np.einsum('bnji,jbti->btn',g,x)
    return b.reshape(D,N),np.repeat(g[:,:,N:,3],32,0)


def dense_fit(a,key,h,features,y):
    g=np.zeros((N,features.shape[1]+6,features.shape[1]+6))
    weights=[]
    for b in range(D//32):
        ix=slice(32*b,32*b+32)
        weights.append(fit(g))
        if key!='dense' and G<=b*32<R:continue
        x=np.concatenate([np.ones((N,32,1)),h[:N,ix],np.broadcast_to(features[ix],(N,32,features.shape[1]))],2)
        g=update(g,x,y[ix].T)
    close(weights,a[key],1e-10)
    w=np.repeat(weights,32,0)
    b=w[:,:,0]+np.einsum('tni,nti->tn',w[:,:,1:5],h[:N])
    return b,w[:,:,5:]


def link(lower,upper):
    b,M=lower
    v,H=upper
    mid=H[:,:,:N]
    direct=H[:,:,N:] if H.shape[2]>N else np.zeros_like(mid)
    return v+np.einsum('bij,bj->bi',mid,b),mid@M+direct,(mid**2)@(M**2)+direct**2


def models(a,c,level,out):
    u=a['act'][:,8]
    lower=np.concatenate([hist(level,1),hist(u)])
    visible=out.copy()
    visible[G:R]=0
    upper=np.concatenate([hist(visible,1),hist(level),hist(u)])
    W=local_fit(a,c,'lower',lower,level,1)
    H=local_fit(a,c,'open',upper,visible,4)
    Q=local_fit(a,c,'relay',upper[:2*N],visible,5)
    freeze=W.copy()
    freeze[G//32:]=W[G//32]
    lo=affine_map(W,lower)
    old=affine_map(freeze,lower)
    op=affine_map(H,upper)
    wrong=affine_map(H,upper,True)
    relay=affine_map(Q,upper[:2*N])
    dl=dense_fit(a,'dense',lower,u,level)
    du=dense_fit(a,'factor',upper,level,visible)
    past=lower[:N,:,-1].T
    b,j=dense_fit(a,'direct',upper,np.column_stack([past,u]),visible)
    direct=(b+np.einsum('bij,bj->bi',j[:,:,:N],past),j[:,:,N:],j[:,:,N:]**2)
    return ([link(lo,op),link(lo,relay),link(lo,wrong),link(old,op),direct,link(dl,du)],
            [(v,j,j**2) for v,j in (lo,dl)])


def choices(model,goals,t=None):
    b,j,h=model
    if t is None:
        votes=np.einsum('tij,ti->tj',j,goals-b)
        penalty=h.sum(1)
    else:
        votes=(SIGNS-b[t])@j[t]
        penalty=h[t].sum(0)
    return np.where(2*votes>penalty,1,np.where(-2*votes>penalty,-1,0))


def prediction(model,u):
    b,j,_=model
    return b+np.einsum('tij,tj->ti',j,u)


def check_actions(a,models,locals_):
    target=.7*a['goal']
    zero=np.zeros_like(target)
    rand=a['random']
    decide_one=lambda x:choices(x,target)
    open_actions=[decide_one(z) for z in models]+[zero,rand]
    local_actions=[decide_one(locals_[0]),zero,rand,decide_one(locals_[1])]
    factual=local_actions[0].copy()
    factual[J:L]=open_actions[0][J:L]
    factual[a['explore']]=rand[a['explore']]
    open_actions.append(factual)
    np.testing.assert_array_equal(np.stack(open_actions,1),a['act'])
    np.testing.assert_array_equal(np.stack(local_actions,1),a['local'])
    for i,m in enumerate(models+[models[0]]*3):
        close(prediction(m,open_actions[i]),a['pred'][:,i])
        if i<6:close(prediction(m,factual),a['factual'][:,i])
    for i,m in enumerate([locals_[0]]*3+[locals_[1]]):
        close(prediction(m,local_actions[i]),a['levelPred'][:,i])
    close(prediction(locals_[0],factual),a['chosen'],1e-10)
    for ix,t in enumerate([J,L]):
        q=np.flatnonzero((SIGNS==target[t]).all(1))[0]
        for k,model in zip([0,3],locals_):
            np.testing.assert_array_equal(choices(model,target,t),a['soloAct'][ix,:,k])
        np.testing.assert_array_equal(a['soloAct'][ix,q],a['local'][t])
        close(a['soloOut'][ix,q],a['level'][t])
        if t==J:
            for k,model in enumerate(models):
                np.testing.assert_array_equal(choices(model,target,t),a['jointAct'][0,:,k])
            np.testing.assert_array_equal(a['jointAct'][0,q],a['act'][t])
            close(a['jointOut'][0,q],a['out'][t])


def histories(x):
    return np.pad(x,((0,0),(3,0)))[:,np.arange(x.shape[1]-1)[:,None]+np.arange(4)]
def fast(s,c,n,a,path,chosen):
    x=np.zeros((2*n,8*D+1))
    x[:n,1:]=path.reshape(-1,n).T
    x[n:,:-1]=np.repeat(a['act'][:,-1].T,8,axis=1)
    f,_,links,_=population(x,2*n,draw(s,c,n,2))
    msg=np.repeat(chosen.T,8,1)
    delta=correct(x[:n],f[:n],[msg[:,:,None]])[:,:,0]
    # Check the correction against two separate readouts on completed batches.
    h=histories(x[:n])
    g=np.zeros((n,7,7))
    priv=np.zeros((n,6,6))
    for t in range(0,D*8,32):
        sl=slice(t,t+32)
        own=np.concatenate([np.ones((n,32,1)),h[:,sl]],2)
        inp=np.concatenate([own,msg[:,sl,None]],2)
        change=(inp@fit(g)[...,None]-own@fit(priv)[...,None])[...,0]
        close(change,delta[:,sl],1e-10)
        y=x[:n,t+1:t+33]-f[:n,sl]
        priv=update(priv,own,y)
        g=update(g,inp,y)
    forecasts=np.stack([f[:n],f[:n]+delta],2)
    loss=((forecasts-x[:n,1:,None])**2).reshape(n,D,8,2).sum((0,2))
    return loss,forecasts[:,::8].transpose(1,0,2)


def audit(s,c,r):
    a=load(s,c,r)
    for k,v in config(s,c,r).items():np.testing.assert_array_equal(a[k],v)
    assert int(a['seed'])==s and all(np.isfinite(v).all() for v in a.values())
    if r=='Changed':
        other=load(s,c,'Stable')
        for key in ['act','out','pred','chosen','level','local']:np.testing.assert_array_equal(a[key][:G],other[key][:G])
    w=np.repeat(a['W'][None],D,0)
    w[G:]=a['V']
    eps=noise(s,c)
    eta=upper_noise(s,c)
    path=actual(c,w,eps,a['act'][:,-1])
    start=np.vstack([np.zeros(N),path[:-1,-1]])
    close(start[TIMES],a['states'])
    level=path.mean(1)
    truth=level@a['H'].T+eta
    close(truth,a['out'][:,-1])
    close(physical(c,start,eps,w,a['local']),a['level'])
    close(physical(c,start,eps,w,a['act'])@a['H'].T+eta[:,None],a['out'])
    for i,t in enumerate([J,L]):
        rep=lambda x:np.repeat(x[t:t+1],256,0)
        def simulate(u):return physical(c,rep(start),rep(eps),rep(w),u)
        close(simulate(a['soloAct'][i]),a['soloOut'][i])
        if i==0:close(simulate(a['jointAct'][0])@a['H'].T+eta[t],a['jointOut'][0])
        for key,zero,random in [('soloAct',1,2)]+([('jointAct',6,7)] if i==0 else []):
            assert (a[key][i,:,zero]==0).all() and (a[key][i,:,random]==a['random'][t]).all()
        np.testing.assert_array_equal(a['jointAct'][0,:,0],a['jointAct'][0,:,8])
    check_actions(a,*models(a,c,level,truth))
    loss,sample=fast(s,c,N,a,path,a['chosen'])
    np.savez_compressed(BASE/'runs'/f'{s}-{c}-{r}-fast.npz',loss=loss,sample=sample[TIMES],
                        first=path[TIMES,0],mean=level[TIMES])
    print(s,c,r,flush=True)


if __name__=='__main__':
    k=int(sys.argv[1])
    for s in SEEDS:audit(s,CASES[k//2],REGIMES[k%2])
