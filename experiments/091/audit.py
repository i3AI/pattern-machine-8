"""Reconstructing controller and sender behavior from factual commands and private data."""
from record import *
def check(x,y):np.testing.assert_allclose(x,y,rtol=1e-7,atol=2e-8)
def exact(x,y):assert np.array_equal(x,y)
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


class AuditBank:
    def __init__(self,k,p,n):
        self.mat=np.zeros((k,p+1,p+1))
        self.xy=np.zeros((k,p+1,n))
        self.w=self.xy.copy()

    def __call__(self,x):
        return x@self.w[:,:-1]+self.w[:,None,-1]

    def put(self,x,y):
        u=np.concatenate((x,np.ones_like(x[:,:,:1])),2)
        self.mat=.9*self.mat+u.swapaxes(1,2)@u
        self.xy=.9*self.xy+u.swapaxes(1,2)@y
        L=np.linalg.cholesky(self.mat+np.eye(self.mat.shape[1]))
        self.w=np.linalg.solve(L.swapaxes(1,2),np.linalg.solve(L,self.xy))


def trajectory(w,a,gain,noise,eta):
    u=gain*a
    s=np.zeros((D+1,)+a.shape[1:])
    y=np.empty_like(u)
    for t in range(D):
        s[t+1],y[t]=physical(w,s[t],u[t],noise[t].swapaxes(0,1),eta[t])
    return s[:-1],y


def choose(s,b,goal):
    cost=np.stack([(b-goal+k*s)**2 for k in [0,1,-1]])
    return np.array([0,1,-1])[cost.argmin(0)]


def traj(w,cmd,gain,noise,eta):
    s=np.zeros((len(cmd),D+1,cmd.shape[2],6));out=np.empty_like(s[:,:D])
    for k in range(D):
        s[:,k+1],out[:,k]=physical(w,s[:,k],cmd[:,k]*gain[:,k],noise[k].transpose(1,2,0,3),eta[:,k])
    return s[:,:D],out
def verify_job(i):
    seeds,n,c,together=job(i)
    x,mask,gain,goal,cmd,eta,noise,change,proj,w=env=world(i)
    s=len(x);sn=s*n
    for k,seed in enumerate(seeds):
        old=prior.inputs(seed,n,c)
        for a,b in zip([mask[k],goal[k],cmd[k],eta[k]],[old[j] for j in (1,3,4,5)]):exact(a,b)
        for h in range(2):exact(noise[h][:,:,k],old[6][h])
        exact(gain[k,-1],old[2][-1])
        for j,t in enumerate(old[7]):
            for a,b in [(x[k,j],old[0][j]),(gain[k,j],old[2][j])]:
                exact(a[:t],b[:t]);exact(a[2816:],b[2816:])
                if not together:exact(a,b)
    check(proj.swapaxes(-1,-2)@proj,np.tile(np.eye(6),(s,n,1,1)))
    exact(np.sort(change,axis=1),np.tile(np.repeat([2816]*3 if together else CHANGES,n//3),(s,1)))
    p=population(env)
    z=read(i);a=data(i);u=z['teachers']
    exact(p['teachers'],u)
    for key in ['msg','full','maps']:assert digest(p[key])==z[key+'_sha'].tobytes()
    _,factual=traj(w,u.swapaxes(1,2),gain[:,:-1].swapaxes(1,2),noise[0],eta[:,:-1].swapaxes(1,2))
    def reshape(v):return v.swapaxes(1,2).reshape(sn,D,6)
    actual=reshape(factual)
    prev=np.zeros_like(actual);prev[:,1:]=actual[:,:-1]
    acts=u.reshape(sn,D,6)
    check(((actual-goal[:,:-1].reshape(sn,D,6))**2).reshape(s,n,32,128,6).mean((1,3,4)),a['source'][:,:,0])
    sensor=x.reshape(sn,D,18);M=mask.reshape(sn,D,18)
    projected=sensor@proj.reshape(sn,18,6)
    level,eff,nxt=[AuditBank(sn,h,6) for h in (6,18,18)]
    temp,back,corr=[AuditBank(3*sn,p0,q0) for p0,q0 in [(6,6),(6,18),(18,6)]]
    last=np.zeros((3*sn,1,6))
    sums=np.zeros_like(p['maps'][:,0,:3]);gram=np.zeros_like(sums[:,0])
    I=np.tile(np.eye(6),(s,4,3,n,1,1))
    for t in range(0,D,B):
        sl=slice(t,t+B);v=sensor[:,sl];h0=eff(v);base=level(prev[:,sl])
        h=np.concatenate([h0,projected[:,sl],nxt(v)])
        left=np.concatenate([last,h[:,:-1]],axis=1)
        last=h[:,-1:]
        before=temp(left);allx=np.tile(v,(3,1,1))
        resid=np.where(np.tile(M[:,sl],(3,1,1)),allx-back(before),0.)
        early=before+corr(resid)
        pick=choose(early[:sn],base,goal[:,:-1,sl].reshape(sn,B,6)) if t else cmd[:,:-1].reshape(sn,B,6)
        exact(acts[:,sl],pick)
        temp.put(left,h);back.put(h,allx);corr.put(resid,h-before)
        action=acts[:,sl]
        eff.put(v,np.where(action==0,h0,action*(actual[:,sl]-base)))
        level.put(prev[:,sl],actual[:,sl]-action*h0)
        nxt.put(sensor[:,max(t-1,0):t+B-1],projected[:,max(t,1):t+B])
        maps=p['maps'][:,t//B]
        check(maps[:,[0,1,3]].swapaxes(-1,-2)@maps[:,[0,1,3]],I[:,[0,1,3]])
        if t:
            prevq=p['maps'][:,t//B-1]
            polar=maps[:,:2].swapaxes(-1,-2)@(sums[:,:2]+.1*prevq[:,:2])
            check(polar,polar.swapaxes(-1,-2))
            assert np.linalg.eigvalsh(polar).min()>-1e-7
            if t>G:
                penalty=1+np.trace(gram,axis1=-1,axis2=-2)[...,None,None]/60
                check(gram@maps[:,2]+penalty*(maps[:,2]-prevq[:,2]),sums[:,2])
                exact(maps[:,3],prevq[:,3])
            else:exact(maps[:,2],maps[:,0]);exact(maps[:,3],maps[:,0])
        else:exact(maps,I)
        for k,obs in [('msg',early),('full',h)]:
            own=obs.reshape(3,s,n,B,6).swapaxes(0,1)
            sent=own[:,None]@maps
            pooled=sent.mean(3).reshape(s,12,B,6).swapaxes(1,2)
            check(pooled,p[k][:,sl,:12])
        check((sent**2).mean((3,5)).reshape(s,12,B).swapaxes(1,2),p['power'][:,sl])
        check(((sent-sent.mean(3,keepdims=True))**2).mean((3,5)).reshape(s,12,B).swapaxes(1,2),p['spread'][:,sl])
        peer=(1-np.eye(n))/(n-1)
        target=np.einsum('ij,sarjtb->saritb',peer,sent[:,:3])
        target[:,1]=sent[:,1].mean(2,keepdims=True)
        sums=.9*sums+own[:,None].swapaxes(-1,-2)@target
        gram=.9*gram+own.swapaxes(-1,-2)@own
    reader_audit(env,p,z,a)
    print('checked',i,flush=True)

def reader_audit(env,p,z,a):
    x,mask,gain,goal,cmd,eta,noise,change,proj,w=env
    u=z['action'];s=len(u)
    g=np.repeat(gain[:,-1,:,None],K,2);g[:,G:,13]*=-1
    state,y=traj(1-w,u,g,noise[1],eta[:,-1,:,None])
    visible=y.copy();visible[:,G:]=np.nan
    prev=np.zeros_like(y);prev[:,1:G+1]=visible[:,:G]
    base=np.empty_like(y);slopes=np.empty_like(y)
    lev,dec=AuditBank(s*K,6,6),AuditBank(s*K,6,6)
    for t in range(0,D,B):
        sl=slice(t,t+B)
        def bat(v):return v[:,sl].swapaxes(1,2).reshape(s*K,B,6)
        b=lev(bat(prev));m=dec(bat(p['msg']))
        base[:,sl]=b.reshape(s,K,B,6).swapaxes(1,2)
        slopes[:,sl]=m.reshape(s,K,B,6).swapaxes(1,2)
        if t<G:
            h=bat(p['full']);q=dec(h);act=bat(u);v=bat(visible)
            lev.put(bat(prev),v-act*q)
            dec.put(h,np.where(act==0,q,act*(v-b)))
    pick=choose(slopes,base,goal[:,-1,:,None])
    pick[:,:B]=cmd[:,-1,:,None];pick[:,G:,12]=0
    exact(u,pick);exact(u[:,:,0],u[:,:,13])
    eps=noise[1].transpose(2,0,3,1,4)
    plus,minus=[physical(1-w,state,g*k,eps,eta[:,-1,:,None])[1] for k in [1,-1]]
    mse0=lambda v:(v*v).sum(-1)/6
    effect=mse0(slopes-.5*(plus-minus))
    metrics=dict(cost=mse0(y-goal[:,-1,:,None]),effect=effect,both=effect+mse0(base-.5*(plus+minus)),
                 power=p['power'],spread=p['spread'])
    for key,v in metrics.items():check(v.reshape(s,32,128,-1).mean(2),a[key])
    ix=(np.arange(s)[:,None],a['times'])
    for name,v in [('base',base),('slope',slopes),('plus',plus),('minus',minus),('y',y),('action',u),('full',p['full'][:,:,:12]),('msg',p['msg']),('goal',goal[:,-1])]:
        check(v[ix],a[name])
    for t in range(G,D,128):
        X=np.concatenate([p['full'][:,t-512:t,:12],np.ones((s,512,12,1))],-1).swapaxes(1,2)
        Y=gain[:,-1,t-512:t]
        mat=X.swapaxes(-1,-2)@X+np.eye(7);L=np.linalg.cholesky(mat)
        q=np.linalg.solve(L.swapaxes(-1,-2),np.linalg.solve(L,X.swapaxes(-1,-2)@Y[:,None]))
        if t==G:fix=q
        for name,beta in [('old',fix),('fresh',q)]:
            f=p['full'][:,t:t+128,:12].swapaxes(1,2)@beta[:,:,:6]+beta[:,:,6:]
            check(((f-gain[:,-1,None,t:t+128])**2).mean((-1,-2)),a[name][:,(t-G)//128])
if __name__=='__main__':verify_job(int(sys.argv[1]))
