"""Independent direct-window calculations of every candidate and choice."""
from run import *
def eq(x,y,tol=1e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)
def check(g,w):
    l=np.linalg.cholesky(g[...,:-1,:-1]+np.eye(g.shape[-1]-1))
    out=np.linalg.solve(l.swapaxes(-1,-2),np.linalg.solve(l,g[...,:-1,-1:]))
    eq(out[...,0],w)
def learn(g,x,y):
    z=np.concatenate([x,y[...,None]],axis=-1)
    return g*.8+z.swapaxes(-2,-1)@z
def fit(x,y):
    xt=x.swapaxes(-2,-1)
    return np.linalg.solve(xt@x+np.eye(x.shape[-1]),xt@y)
def split(x,y):
    # Penalized residuals computed directly from raw sliding windows.
    win=lambda a:np.lib.stride_tricks.sliding_window_view(a,24,axis=1)[:,::4].swapaxes(-2,-1)
    X=win(x);Y=win(y)
    def loss(q):
        a=X[:,:,q];b=Y[:,:,q];p=fit(a,b)
        return ((b-a@p)**2).sum((-2,-1))+(p*p).sum((-2,-1))
    return loss(slice(None))-loss(slice(12))-loss(slice(12,None))
def maxima(delta):
    spans=np.lib.stride_tricks.sliding_window_view(np.pad(delta,((0,0),(2,2)),constant_values=-np.inf),5,axis=1)
    return spans.argmax(-1)==2
def codes(x,y):
    c=fit(x,y)@fit(y,x)
    return c/np.linalg.norm(c,axis=(-2,-1),keepdims=True)
def reconstruct(s,n,d,b,a,q):
    T=n*20;r=np.random.default_rng([s,n,76,b]);t=np.arange(B)
    tag=r.normal(size=(B,T,2))
    def sample(shape):
        phi=r.uniform(0,2*np.pi,shape+(1,));z=r.random(phi.shape)
        if bool(d)^(8<=b<16):
            return np.sqrt(2)*np.sin(phi+(.5+z*3)*np.arange(8)*np.pi/4)
        u=phi+(z*2-1)*np.arange(4)
        return (np.sqrt(2)*np.stack([np.cos(u),np.sin(u)],-1)).reshape(shape+(8,))
    x=sample((B,T))
    lens=np.diff(q['end'],prepend=0,axis=-1)
    assert lens.min()>=12 and lens.max()<=28 and np.all(lens.sum(1)==T)
    i=(q['end']-lens+t[:,None]*T).ravel()
    sums=np.add.reduceat(tag.reshape(-1,2),i,axis=0).reshape(B,n,2)
    angle=(sums@a['direction'][b*B:(b+1)*B,:,None])[...,0]/np.linalg.norm(sums,axis=-1)
    idx=(abs(angle)*6+r.gumbel(size=(B,n))).argmax(1)
    eq(idx,q['ix']);eq(angle[t,idx]>0,q['useful'])
    lo=q['end'][t,idx]-lens[t,idx];hi=q['end'][t,idx]
    eq(np.column_stack([lo,hi]),q['truth'])
    values=np.add.reduceat(x.reshape(-1,8),i,axis=0).reshape(B,n,8)[t,idx]/np.sqrt((hi-lo)[:,None])
    expected=np.where(q['useful'][:,None],values,sample((B,)))+r.normal(0,.08,(B,8))
    eq(q['target'],expected)
    eq(q['payload'],np.concatenate([tag@a['Q'],x],-1)+r.normal(0,.08,(B,T,10)))
    eq(np.linalg.norm(q['opts'],axis=-1),1);eq(np.linalg.norm(q['v'],axis=-1),1)
    eq(q['motor']@q['motor'].swapaxes(-2,-1),np.broadcast_to(np.eye(2),(B,n,2,2)))
    if b<8 or b>=16:eq(q['sensor'],q['test'])
    else:
        ev=np.linalg.eigvalsh(q['test']@q['test'].swapaxes(-1,-2))
        eq(ev,np.broadcast_to([.55**2,1.6**2],ev.shape))
def audit(s,n,d):
    r=read(s,n,d);a=draw(s,n);T=20*n;k=n//4
    cg=np.zeros((2,5,5));wg=np.zeros((37,37));pg=np.zeros((7,6,6));rg=pg.copy()
    t=np.arange(B);row=t[:,None];last=np.arange(20,T,20)
    hist=np.vstack([np.zeros((2,2)),a['context']])
    eq(a['W']@a['W'].T,np.eye(6));eq(a['Q']@a['Q'].T,np.eye(2))
    for b in range(N//B):
        g=slice(B*b,B*(b+1));q=block(s,n,d,b,a);reconstruct(s,n,d,b,a,q)
        eq(q['truth'],r['truth'][g]);eq(q['useful'],r['useful'][g])
        w,cw,pw,rw=(r[z][b] for z in ('ww','cw','pw','rw'))
        check(wg,w.ravel());check(cg,cw);check(pg,pw);check(rg,rw)
        v=q['v'];z=q['z']
        if b:
            slope=v@w
            u0=slope/np.maximum(.25,np.linalg.norm(slope,axis=-1,keepdims=True)**2)
            p=slope/np.linalg.norm(slope,axis=-1,keepdims=True)
            spare=z-(z*p).sum(-1,keepdims=True)*p
            u=u0+np.sqrt(5)*spare/np.linalg.norm(spare,axis=-1,keepdims=True)
        else:u=z
        actual=(v*(u@a['W'].T)).sum(-1)+q['miss']
        eq(((actual-1)**2).sum(1),r['work'][g]);eq((u*u).sum((1,2)),r['energy'][g])
        wg=learn(wg,(v[...,None]*u[...,None,:]).reshape(-1,36),actual.ravel())
        m=np.stack([q['motor'][i,np.searchsorted(e,np.arange(T),side='right')] for i,e in enumerate(q['end'])])
        y=(m@u[:,:T,:,None])[...,0]
        if q['tone']:y=1.5*np.tanh(y)
        y=y@q['sensor']+q['reading'][:,:T]
        test=u[:,T:]@q['motor'][t,q['ix']].swapaxes(-1,-2)
        if d:test=1.5*np.tanh(test)
        test=test@q['test']+q['reading'][:,T:]
        query=codes(u[:,T:],test)
        checks=[maxima(split(x,y)) for x in [u[:,:T],np.ones((B,T,1))]]
        eq(np.packbits(np.stack(checks,1),axis=-1),r['mask'][g])
        h=np.hstack([hist[t+b*B+1],hist[t+b*B]])
        forecast=h@cw.T;eq(forecast,r['forecast'][g])
        cg=learn(cg,np.broadcast_to(h,(2,B,4)),a['context'][g].T)
        # Check each start and end against the relevant candidate stream.
        sums=np.pad(q['payload'].cumsum(1),((0,0),(1,0),(0,0)))
        menus=[[] for _ in range(7)]
        for i in t:
            cols=[np.flatnonzero(c[i])*4+12 for c in checks]
            for j,cuts in enumerate(cols+[last,np.arange(20,T,20),np.arange(20,T,4),q['end'][i,:-1],cols[0]]):
                menus[j].append(np.append(cuts,T))
            last=cols[0]
        pay=(q['opts']@q['target'][...,None])[...,0]
        eq(pay,r['pay'][g])
        basis=np.zeros((B,9,8));terms=[]
        for j,menu in enumerate(menus):
            counts=np.array([len(x) for x in menu]);eq(counts,r['count'][g,j])
            assert counts.min()>=k
            end=np.zeros((B,max(counts)),int)
            live=np.arange(end.shape[1])[None]<counts[:,None]
            end[live]=np.concatenate(menu)
            start=end-20 if j==4 else np.column_stack([np.zeros(B,int),end[:,:-1]])
            start[~live]=0
            tags=sums[row,end,:2]-sums[row,start,:2]
            tags/=np.maximum(np.linalg.norm(tags,axis=-1,keepdims=True),1e-12)
            fs=np.stack([np.ones_like(end)]+[tags[:,:,a0]*forecast[:,None,h0] for a0 in range(2) for h0 in range(2)],-1)
            priority=fs@pw[j] if j!=6 else np.zeros_like(end,float)
            ties=np.where(live,q['ties'][row,end-1],-1.)
            ix=ties.argsort(axis=1)[:,-(k//4):];priority[row,ix]=np.inf;priority[~live]=-np.inf
            idx=np.argsort(priority,axis=1,stable=True)
            if j==6 or b==0:idx=np.argsort(ties,axis=1)
            else:
                # Stable sort after ordering by the secondary key.
                order=ties.argsort(axis=1)
                idx=order[row,np.argsort(priority[row,order],axis=1,stable=True)]
            idx=idx[:,-k:];lo=start[row,idx];hi=end[row,idx]
            eq(lo,r['left'][g,j]);eq(hi,r['right'][g,j])
            length=hi-lo
            # Direct zero-padded fits, without prefix moments.
            offsets=np.arange(length.max())
            tick=(lo[...,None]+offsets)%T;keep=(offsets<length[...,None])[...,None]
            vals=codes(u[t[:,None,None],tick]*keep,y[t[:,None,None],tick]*keep)
            sim=(vals*query[:,None]).sum((-1,-2))
            eq(sim,r['sim'][g,j],5e-8)
            win=np.where(sim.max(1)<.65,-1,sim.argmax(1));eq(win,r['win'][g,j])
            content=(sums[row,hi,2:]-sums[row,lo,2:])/np.sqrt(length[...,None])
            value=content[t,win]*(win>=0)[:,None];feats=fs[row,idx];selected=feats[t,win]
            basis[:,j]=value*(selected@rw[j])[:,None]
            if j==0 and b>=8:basis[:,8]=value*(selected@r['rw'][8,0])[:,None]
            terms.append((value,feats,selected,win))
        predictions=basis@q['opts'].swapaxes(-1,-2);c=predictions.argmax(2)
        eq(c,r['choice'][g]);eq(predictions.max(-1),r['pred'][g]);eq(pay[row,c],r['reward'][g])
        for j,(value,feats,selected,win) in enumerate(terms):
            reward=pay[t,c[:,j]];dot=(value*q['opts'][t,c[:,j]]).sum(1)
            credit=(np.arange(k)==win[:,None])*(2*reward*dot-dot*dot)[:,None]
            pg[j]=learn(pg[j],feats.reshape(-1,5),credit.ravel())
            rg[j]=learn(rg[j],selected*dot[:,None],reward)
    print(s,n,d,'verified',flush=True)
if __name__=='__main__':audit(*job(int(sys.argv[1])))
