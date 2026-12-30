"""Independent prequential replay. Rebuild every estimate and action with Cholesky solves."""
from run import *


def check(a,b):
    np.testing.assert_allclose(a,b,atol=2e-9,rtol=1e-9)


class AuditFit:
    def __init__(self,p,n):
        self.gram=np.zeros((p+1,p+1))
        self.cross=np.zeros((p+1,n))
        self.w=np.zeros_like(self.cross)

    def __call__(self,x):
        return x@self.w[:-1]+self.w[-1]

    def update(self,x,y):
        a=np.column_stack([x,np.ones(B)])
        self.gram=.9*self.gram+a.T@a
        self.cross=.9*self.cross+a.T@y
        l=np.linalg.cholesky(self.gram+np.eye(len(self.gram)))
        self.w=np.linalg.solve(l.T,np.linalg.solve(l,self.cross))


def physical(w,state,drive,noise,eta):
    v=np.rint(6*state)+6 if w else state
    total=0
    for t in range(8):
        u=drive if t>2 else 0
        if w:
            v=(v+2*(noise[...,t,:]<.5-.045*(v-6)+.22*u)-1).clip(0,12)
            total=total+(v-6)/48
        else:
            v=v*.84+.19*u+noise[...,t,:]
            total=total+v/8
    return (v if not w else (v-6)/6),total+eta


def rebuild(a,x,mask):
    n,p=a['cmd'].shape[-1],x.shape[-1]
    enc=AuditFit(p,n)
    time=AuditFit(n,n)
    back=AuditFit(n,p)
    correct=AuditFit(p,n)
    add=AuditFit(p,n)
    flat=AuditFit(n+p,n)
    now=AuditFit(p,n)
    relay=AuditFit(n,n)
    base=[AuditFit(n,n) for _ in ROLES]
    direct=[AuditFit(2*p,n) for _ in ROLES]
    y=a['y']
    slopes=np.empty_like(a['act'],dtype=float)
    b=np.empty_like(y)
    z=np.zeros((D+1,n))
    expected=np.zeros_like(x)
    prev=np.zeros_like(y)
    prev[:,1:]=y[:,:-1]
    prev[1,G+1:]=0
    check(prev[:,TIMES],a['previous'])
    last=np.vstack([np.zeros(p),x[:-1]])
    for t in range(0,D,B):
        j=slice(t,t+B)
        if t==G:
            import copy
            frozen=copy.deepcopy([time,back,correct])
        visible=np.where(mask[j],x[j],0)
        # Construct the history from the previous complete event of each row.
        h=np.vstack([z[t],enc(x[t:t+B-1])])
        f=time(h)
        expected[j]=back(f)
        err=visible-np.where(mask[j],expected[j],0)
        false=visible-np.where(mask[j],expected[j][:,np.arange(p)-1],0)
        best=f+correct(err)
        old=best
        if t>=G:
            prior=frozen[0](h)
            old=prior+frozen[2](np.where(mask[j],x[j]-frozen[1](prior),0))
        full=enc(x[j])
        z[t+1:t+B+1]=full
        joint=np.column_stack([h,visible])
        msgs=np.stack([best,f+add(visible),flat(joint),now(visible),f,
                       f+correct(false),old,full],axis=1)
        slopes[0,j,:8]=msgs
        slopes[1,j,:8]=relay(msgs)
        raw=np.column_stack([last[j],visible])
        for q in range(2):
            b[q,j]=base[q](prev[q,j])
            slopes[q,j,8]=direct[q](raw)
            slopes[q,j,9:]=slopes[q,j,:1]
            if q and t>=G:continue
            target=(y[q,j]-b[q,j])*a['cmd'][q,j]
            direct[q].update(raw,target)
            base[q].update(prev[q,j],y[q,j])
            if q:relay.update(full,target)
            else:enc.update(x[j],target)
        for net,u,v in [(time,h,full),(back,full,x[j]),(correct,err,full-f),(add,visible,full-f),
                        (flat,joint,full),(now,visible,full)]:net.update(u,v)
    check(z[1:][TIMES],a['z'])
    check(b[:,TIMES],a['base'])
    check(slopes[:,TIMES],a['slope'])
    check(expected[TIMES],a['expected'])
    return b[:,:,None],slopes


def audit(seed,d,c):
    order,signs,init,flip,axes,mix,dis,noise,masks,cmd,goal,eps,eta=inputs(seed,d)
    i=CASES.index(c)
    ww=[i,1-i]
    mask=masks[i]
    assert np.all(mask.sum(1)==2*d)
    check(np.sort(abs(axes),axis=2)[:,:,-2:],np.broadcast_to([.25,.75],(2,2*d,2)))
    for r in REGIMES:
        a=load(seed,d,c,r)
        for k,v in dict(seed=seed,order=order,signs=signs,axes=axes,mix=mix[i],mask=mask,
                        cmd=cmd[ww],goal=goal[ww]).items():check(a[k],v)
        event=a['event']
        check(event[0],init)
        pre=event[:-1][:,order]*signs*flip[1:]
        if r=='Change':pre[G-1:]*=-1
        check(event[1:],pre)
        x=event@mix[i,:d]+dis[i]@mix[i,d:]+noise[i]
        check(x[TIMES],a['x'])
        b,s=rebuild(a,x,mask)
        goal_error=b-.7*a['goal'][:,:,None]
        actions=np.argmin(np.stack([np.broadcast_to(goal_error**2,s.shape),(goal_error+s)**2,
                                    (goal_error-s)**2]),axis=0)
        actions[actions==2]=-1
        actions[:,:,9]=0
        actions[:,:,10]=a['cmd']
        np.testing.assert_array_equal(actions,a['act'])
        pred=b+s*a['cmd'][:,:,None]
        check(pred[:,TIMES],a['pred'])
        check((b+s*actions)[:,TIMES],a['alt'])
        for q,w in enumerate(ww):
            force=1.5*np.einsum('td,nd->tn',event,axes[w])
            states=np.zeros((D+1,2*d))
            readings=np.empty_like(a['y'][q])
            for t in range(D):
                states[t+1],readings[t]=physical(w,states[t],cmd[w,t]*force[t],eps[w,t],eta[w,t])
            check(readings,a['y'][q])
            _,out=physical(w,states[:-1,None],actions[q]*force[:,None],eps[w,:,None],eta[w,:,None])
            check(out[:,10],readings)
            check(out[TIMES],a['out'][q])
            check(((out-.7*goal[w,:,None])**2).mean(-1),a['cost'][q])
            check(((pred[q]-readings[:,None])**2).mean(-1),a['forecast'][q])
        if r=='Same':same=a
        else:
            for k in ['act','cost','forecast','y']:check(same[k][:,:G],a[k][:,:G])
            alt=run(seed,d,c,r,True)
            for k in a:np.testing.assert_array_equal(alt[k],a[k])
        # Perturb all late readings on one row. No unprivileged
        # prediction may change on or before the first modified row.
        xi=x.copy()
        start=G+5
        xi[start,~mask[start]]+=50
        bx,sx,_,_,_=predict(xi,mask,a['cmd'],a['y'])
        check(bx[:,:start+1],b[:,:start+1,0])
        check(sx[:,:start+1,:7],s[:,:start+1,:7])
        check(sx[:,:start+1,8:],s[:,:start+1,8:])
        assert np.max(abs(sx[0,start,7]-s[0,start,7]))>1e-4


if __name__=='__main__':
    i=int(sys.argv[1])
    d,c=WIDTHS[i//2],CASES[i%2]
    for seed in SEEDS:audit(seed,d,c)
    print(d,c,'20 pairs verified')
