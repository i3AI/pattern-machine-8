"""Separate evaluator, including independent diagnostic teaching and fitted weights."""
from audit import prior,validate,eq
from score import *
def verify(s,k,d):
    r=read(s,k,d);a,q,l,comp,desc=prepare(s,k,d)
    with np.load(BASE/'diagnostic'/path(s,k,d).name) as v:
        target,choice,pred,sel,weights,center=[v[t] for t in ('target','choice','pred','port','weights','center')]
    truth,x,y,e,j=sensing(s,k,a,l)
    u,_,sensor,*_=old.base.experience(a)
    times=12*np.arange(1,N+1)
    qt=prior.key(u,sensor,np.maximum(times-16,0),np.minimum(times+16,T))
    eq(center,qt)
    issued=desc[0][[0,1,1]]
    eq(target[2],issued[2])
    moment=[np.zeros((3,7,7)),np.zeros((3,289,289)),np.zeros((3,4,37,37))]
    pending=None
    for b,row in enumerate(weights):
        t=slice(b*64,(b+1)*64);idx=np.arange(64);mi=np.arange(3)[:,None]
        for c in [0,1]:
            zz=np.maximum(0,qt[t]@desc[4][b,c].T)**8
            eq(zz/np.maximum(1.e-100,np.linalg.norm(zz,axis=1,keepdims=True)),target[c,t])
        f,h,p=np.split(row,[6,294],axis=1);p=p.reshape(3,4,36)
        for g,w in zip(moment,[f,h,p]):validate(g,w)
        opt=a['opts'][t]
        beta=np.einsum('mbi,mji->mbj',issued[:,t],p)
        m=np.where(e[t],j[t],np.abs(beta).argmax(2))
        eq(m,sel[:,t])
        signal=np.einsum('mbi,bji->mbj',x[0,t][idx,m],opt)
        cue=(opt@a['cue'][t,:,None])[...,0]
        item=(opt@r['mem'][t,:,None])[...,0]
        phi=np.zeros((3,64,8,6));phi[...,0]=cue
        for w in range(3):phi[...,1+w]=item*r['sim'][t,None]**w
        phi[...,4]=np.einsum('mbi,mij,baj->mba',issued[:,t],h.reshape(3,36,8),opt)
        phi[...,5]=signal*beta[mi,idx,m,None]
        scores=np.einsum('mbai,mi->mba',phi,f)
        pick=scores.argmax(2)
        eq(pick,choice[:,t]);eq(pred[:,t],scores.max(2))
        reward=y[t][idx,pick]
        real=phi[mi,idx,pick]
        residual=reward-(real[:,:,:5]*f[:,None,:5]).sum(-1)
        def update(g,v,y):
            joined=np.column_stack([v,y]);g+=joined.T@joined
        moment[0]*=.8
        for l0 in range(3):update(moment[0][l0],real[l0],reward[l0])
        if pending is not None:
            m0,v0,o0,u0,b0,res0=pending
            moment[1]*=.98;moment[2]*=.98
            for l0 in range(3):
                update(moment[1][l0],(v0[l0,:,:,None]*o0[l0,:,None]).reshape(64,288),u0[l0])
                for c in range(4):
                    ok=m0[l0]==c
                    update(moment[2][l0,c],v0[l0,ok]*b0[l0,ok,None],res0[l0,ok])
        pending=m,target[:,t],opt[idx,pick],reward,signal[mi,idx,pick],residual
    ticks=np.arange(N);idx=np.searchsorted(r['ends'],times)
    first=(r['visit']==1)&np.isin(ticks,np.unique(idx,return_index=True)[1])
    age=times-np.r_[0,r['ends']][idx];change=np.arange(2048,4096)
    def which(cond):return change[cond[change]]
    def pack(v):return np.concatenate([v[:,:12],(v[:,12:].sum(1)/4)[:,None]],1)
    actual=np.take_along_axis(y.T[None],r['choice'],axis=1)
    forced=np.vstack([actual[0,[0,1,3]],y[ticks,choice]])
    err=(actual-r['pred'])**2
    rows={};diag={}
    for w,ls in dict(Life=ticks,Change=change,Start=ticks[:2048],Return=ticks[4096:],EarlyChange=change[:128],
        EarlyReturn=ticks[4096:4224],First=which(first),AllFirst=ticks[first],Short=which(first&(age<7)),
        Long=which(first&(age>=7)),Updated=which(r['visit']>2)).items():
        rows[w]=dict(count=len(ls),payoff=pack(actual)[:,:,ls].mean(-1),regret=pack(y.max(1)-actual)[:,:,ls].mean(-1),
            mse=pack(err)[:,:,ls].mean(-1),work=r['work'][ls].mean(),energy=r['energy'][ls].mean(),
            hit=(r['port'][:,:,ls]==abs(truth).argmax(-1)[:,None,ls]).mean(-1),
            coverage=np.count_nonzero(r['reply'][ls]+1)/len(ls),
            overlap=(desc[0][:3,ls]*desc[1][:3,ls]).sum(-1).mean(1),
            changed=(desc[0][:3,ls].argmax(2)!=desc[1][:3,ls].argmax(2)).mean(1))
        if w in ('First','Life','Updated'):diag[w]=forced[:,ls].mean(1)
        if w in ('First','Life'):
            who=r['obj'][ls];fam=r['family'][ls];win=r['best'][:,ls]
            # Independent pair counts by frequency tables for each identity.
            def tally(key):
                _,inv=np.unique(key,return_inverse=True)
                counts=np.bincount(inv)
                tab=np.zeros((3,len(counts),36),int)
                for p in range(3):np.add.at(tab[p],(inv,win[p]),1)
                return np.r_[counts@counts,(tab**2).sum((1,2))]
            distinct=tally(fam)-tally(who)
            other=tally(np.zeros_like(who))-tally(fam)
            rows[w]['pairs']=np.column_stack([distinct[1:]/distinct[0],other[1:]/other[0]])
    return rows,diag
def check():
    Z,D=[json.loads((BASE/f).read_text()) for f in ('summary.json','diagnosis.json')]
    draws=np.random.default_rng(885).choice(12,(20000,12))
    def stats(v,expected):
        eq([v.mean(),*np.quantile(v[draws].mean(1),[.025,.975]),sum(v>0),np.median(v),v.min(),88500+v.argmin()],expected)
    for k0,(k,d) in cases.items():
        data=[json.loads((BASE/'scores'/path(s,k,d).with_suffix('.json').name).read_text()) for s in SEEDS]
        for w,z in Z[k0].items():
            for field,ref in z['raw'].items():
                a=np.stack([x[0][w][field] for x in data])
                eq(a,ref);eq(a.mean(0),z['means'][field])
            val=np.array(z['raw']['payoff'])
            for label,v in zip(['Linked','Private','Difference'],[val[:,0],val[:,1],val[:,0]-val[:,1]]):
                for i,j in pairs:stats(v[:,i]-v[:,j],z[label][name(i,j)])
        for w,z in D[k0].items():
            v=np.stack([x[1][w] for x in data])
            eq(v,z['raw']);eq(v.mean(0),z['means'])
            for label,i,j in [('PartCenter',0,3),('WholeCenter',1,4),('WholeNow',1,5),('CenterPartNow',3,2),('CenterWholeNow',4,5)]:
                stats(v[:,i]-v[:,j],z[label])
        print('verified',k0)
if __name__=='__main__':
    if len(sys.argv)>1:
        args=job(int(sys.argv[1]))
        (BASE/'scores'/path(*args).with_suffix('.json').name).write_text(json.dumps(verify(*args),default=lambda x:x.tolist(),allow_nan=False))
    else:check()
