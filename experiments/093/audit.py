from run import *
def eq(x,y):
    np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-8)
def exact(x,y):np.testing.assert_array_equal(x,y)
def solve(a,b):
    l=np.linalg.cholesky(a+np.eye(a.shape[-1]))
    return np.linalg.solve(l.swapaxes(-1,-2),np.linalg.solve(l,b))
def physical(w,drive,noise,eta):
    # time first, replicas, participants, channels. No shared state across participants.
    state=np.zeros_like(drive[0])
    states=np.empty_like(drive);obs=np.empty_like(drive)
    for t in range(len(drive)):
        states[t]=state
        v=np.rint(6*state)+6 if w else state
        y=0
        for j in range(8):
            u=drive[t] if j>=3 else 0
            if w:
                v=(v+2*(noise[t,j]<.5-.045*(v-6)+.22*u)-1).clip(0,12)
                y=y+(v-6)/48
            else:
                v=v*.84+.19*u+noise[t,j];y=y+v/8
        state=(v-6)/6 if w else v
        obs[t]=y+eta[t]
    return states,obs
def choose(f,g):
    costs=np.array([(a*f-g)**2 for a in [0,1,-1]])
    return np.array([0,1,-1])[costs.argmin(0)]
def tr(x):return x.swapaxes(-1,-2)
def bias(x):return np.concatenate([x,np.ones_like(x[...,:1])],axis=-1)
def check(i):
    t0=time.time();seeds,n,w=job(i);s=len(seeds)
    z=read(i)
    signs,groups,link,axes,x,g,goals,cmd,eta,hn,rn=env=world(i)
    exact(np.array([digest(*env)],'V32'),z['world_sha'])
    for name,v in zip(['signs','groups','link','axes'],env[:4]):exact(z[name],v)
    for h in range(s):
        assert len(set(map(tuple,signs[h,:F,:2])))==3
        for b in range(F,T):assert np.all(signs[h,b,:2]==(1 if b%16<8 else -1))
        exact(np.bincount(groups[h]),np.repeat(n//4,4))
        for j,(l,r) in enumerate(link[h]):
            assert l!=r
            if j==n:assert (l,r)==(0,1)
            else:assert (l==groups[h,j] if groups[h,j]<2 else l>=2) and r>=2
        assert not (signs[h,:F,:2].sum(1)==2).any()
    eq(tr(axes)@axes,np.broadcast_to(np.eye(2),(s,n+1,2,2)))
    idx=np.arange(s)[:,None,None]
    coef=sum(signs[idx,np.arange(T)[None,:,None],link[:,None,:,c]][...,None]*axes[:,None,:,:,c] for c in range(2))
    gg=(x.swapaxes(2,3)@(1.2*coef.reshape(s,T,n+1,2,2))).swapaxes(2,3)
    eq(g,gg.clip(-2,2))
    actor=z['actor'];acts=z['actions']
    exact(actor[:,0],cmd)
    def tm(a):return a.reshape(s,D,-1,2).transpose(1,0,2,3)
    def bat(a):return a.transpose(1,0,2,3).reshape(s,T,B,-1,2)
    _,hy=physical(w,tm(g[:,:,:,:n]*actor[:,:,:,:n]),hn,tm(eta[:,:,:,:n]))
    _,idle=physical(w,np.zeros_like(hy),hn,tm(eta[:,:,:,:n]))
    loss=lambda x:np.square(x).mean(-1)
    eq(np.stack([loss(bat(q)-goals[:,:,:,:n]).mean((2,3)) for q in (hy,idle)],-1),z['hc'])
    a=np.concatenate([np.broadcast_to(actor[:,:F,:,-1:],(s,F,B,K,2)),acts],axis=1)
    st,out=physical(1-w,tm(g[:,:,:,-1:]*a),rn,tm(eta[:,:,:,-1:]))
    before=bat(out)[:,:F,:,0]
    eq(bat(st)[:,F,0],np.repeat(z['start'],K,1))
    eq(loss(before[:,-64:]-goals[:,F-64:F,:,-1]).mean((1,2)),z['before'])
    y=np.zeros_like(x);y[:,:,:,:n]=bat(hy);y[:,:F,:,-1]=before
    v=y.sum(-1)
    eq(v[:,:T-1,:,:n].transpose(0,1,3,2).reshape(s,T-1,n,4,8).mean(-1),z['raw'][:,:T-1])
    gram=np.zeros((s,n+1,5,5));rhs=gram[...,:1].copy()
    pw=np.zeros_like(z['persistent']);fresh=np.zeros_like(pw)
    for b in range(T-1):
        m=n+1 if b<F-2 else n
        design=bias((x[:,b,:,:m,:,None]*actor[:,b,:,:m,None,:]).reshape(s,B,m,4).transpose(0,2,1,3))
        at=tr(design);q=at@design;r=at@v[:,b,:,:m,None].transpose(0,2,1,3)
        fresh[:,b,:m]=solve(q,r)[...,:4,0]
        gram[:,:m]=.9*gram[:,:m]+q
        rhs[:,:m]=.9*rhs[:,:m]+r
        if b+2<T:pw[:,b+2]=solve(gram,rhs)[...,:4,0]
    eq(fresh,z['fast']);eq(pw,z['persistent'])
    f=np.einsum('stbui,stuij->stbuj',x,pw.reshape(s,T,n+1,2,2))
    chosen=choose(f,goals);chosen[:,0]=cmd;chosen[:,F:,:,-1]=0
    exact(actor,chosen)
    # Learn from earlier observations only and solve again using an augmented design.
    for h in range(s):
        dst=fresh[h,2:F-2,-1]
        def regression(train,test,record=False):
            design=bias(train.reshape(len(dst),-1));p=design.shape[1]
            mat=np.vstack([design,np.eye(p)])
            t=np.vstack([dst,np.zeros((p,4))])
            fit=np.linalg.lstsq(mat,t,rcond=None)[0]
            if record:eq(np.roll(fit,1,axis=0),z['weights'][h])
            return bias(test.reshape(len(test),-1))@fit,((design@fit-dst)**2).mean()
        train=fresh[h,:F-4,:n];test=fresh[h,F-2:T-2,:n]
        expect={}
        expect['Joint']=regression(train,test,True)[0]
        for key,a0,a1 in [('State',pw[h,2:F-2,:n],pw[h,F:,:n]),('Pool',train.mean(1),test.mean(1)),
                        ('Raw',z['raw'][h,:F-4],z['raw'][h,F-2:T-2]),
                        ('Given',signs[h,2:F-2,:2],signs[h,F:,:2])]:
            expect[key]=regression(a0,a1)[0]
        a0=[regression(train[:,j],test[:,j]) for j in range(n)]
        err=[row[1] for row in a0];eq(err,z['residual'][h])
        best=np.argmin(err);assert best==z['best'][h]
        expect['One']=a0[best][0]
        expect['Stale']=regression(train,fresh[h,F-18:T-18,:n])[0]
        expect['Off']=regression(train,test[:,np.arange(n)-1])[0]
        expect['Private']=expect['Idle']=np.tile(pw[h,F,-1],(T-F,1))
        for j,key in enumerate(['DropA','DropB','DropOther']):
            mask=groups[h]==j;replaced=test.copy()
            replaced[:,mask]=train[:,mask].mean(0)
            expect[key]=regression(train,replaced)[0]
        eq(np.stack([expect[k] for k in NAMES],1),z['maps'][h])
    slopes=np.stack([x[:,F:,:,-1]@z['maps'][:,:,k].reshape(s,T-F,2,2) for k in range(K)],3)
    newgoal=goals[:,F:,:,-1,None]
    pred=choose(slopes,newgoal);pred[:,:,:,8]=0;exact(pred,acts)
    yy=bat(out)[:,F:]
    eq(loss(yy-newgoal).mean(2),z['cost']);eq((abs(acts)).mean((2,4)),z['active'])
    def alternate(sign):
        val=st[F*B:]
        vv=np.rint(6*val)+6 if not w else val
        y0=0
        for j in range(8):
            drive=sign*tm(g[:,:,:,-1:])[F*B:] if j>=3 else 0
            noise=rn[F*B:,j]
            if not w:
                vv=(vv+2*(noise<.5-.045*(vv-6)+.22*drive)-1).clip(0,12)
                y0=y0+(vv-6)/48
            else:
                vv=.84*vv+.19*drive+noise;y0=y0+vv/8
        return y0.transpose(1,0,2,3).reshape(s,T-F,B,K,2)+eta[:,F:,:,-1:]
    pos,neg=alternate(1),alternate(-1)
    eq(loss(slopes-(pos-neg)/2).mean(2),z['effect'])
    ix=(np.arange(s)[:,None],z['times']//B,z['times']%B)
    for key,value in dict(y=yy,input=x[:,F:,:,-1],goal=newgoal[:,:,:,0],action=acts,slope=slopes,plus=pos,minus=neg).items():eq(value[ix],z[key])
    print('verified',i,round(time.time()-t0,1),flush=True)
if __name__=='__main__':check(int(sys.argv[1]))
