"""Check the entire upstream 085 actor and independently reconstruct signed effects and all fits."""
from score import *
prior_audit=importlib.import_module('experiments.085.audit')
eq=prior_audit.eq
validate=prior_audit.validate
def check_env(r,s,k,d):
    rng=np.random.default_rng([86,s,k])
    eq(r['ctx'],rng.choice([-1,1],size=N));eq(r['noise'],rng.standard_normal(N))
    eq(r['goal'],np.r_[np.zeros(3072),.85*rng.choice([-1,1],64).repeat(32),np.zeros(1024)])
    eq(r['delay'],np.repeat([3,7,3],[1536,2048,N-3584]))
    eq(r['tone'],np.repeat([d,1-d,d],N//3))
    t=np.arange(N);paid=r['reward'][t,r['choice']];receipt=paid*r['ctx']
    due=np.zeros((M,N+8))
    for delay in (3,7):due[:,delay:delay+N]+=receipt*(r['delay']==delay)
    x=r['level'];eq(x[:,0],0)
    rhs=np.where(r['tone'],1.8*np.tanh((x[:,:-1]*.92+due[:,1:N+1]*.34)/1.8),
                 x[:,:-1]*.84+.30*due[:,1:N+1])+.08*r['noise']
    eq(x[:,1:],rhs)
    return paid,receipt,due
def audit(s,k,d):
    a,r,q,x,desc=prior_audit.inputs(s,k,d)
    paid,receipt,due=check_env(r,s,k,d)
    logs,weights,(beta,features)=act(desc,a['cue'],r['mem'],r['sim'],a['opts'],r['reward'],x[0],r['explore'],r['draw'],**world(s,k,d),details=True)
    eq(digest(*weights),r['fit_sha'])
    for key,v in logs.items():
        if key in ('pred','future'):
            eq(digest(v),r[key+'_sha'])
            v=np.take_along_axis(v,np.stack([r['choice'],(r['choice']+1)%8],-1),-1)
        assert np.array_equal(v,r[key]),key
    original=prior85.simulate(desc,a['cue'],r['mem'],r['sim'],a['opts'],r['reward'],x[0],r['explore'],r['draw'])[0]
    for label in ('choice','port','pred'):
        eq(original[label][1],r['pred'][6,:,0] if label=='pred' else logs[label][6])
    fast=np.zeros((M,7,7));high=np.zeros((M,289,289));ports=np.zeros((M,4,37,37))
    causal=np.zeros((7,15,15));response=np.zeros((7,15,8));back=np.zeros((7,N,15));done=0
    current=r['level']
    i=np.arange(B);ms=np.arange(M)[:,None];pending=None
    for b,(row,L) in enumerate(zip(*weights)):
        t=B*b;sl=slice(t,t+B);tick=t+i
        f,h,p=np.split(row,[6,294],axis=1);p=p.reshape(M,4,36)
        for g,w in [(fast,f),(high,h),(ports,p)]:validate(g,w)
        if t:
            ready=np.arange(done,t-7);done=t-7
            assert max(ready)+8==t and len(ready)<=B
            causal*=.8;response*=.8
            for l in range(7):
                v=back[l,ready]
                causal[l]+=v.T@v
                response[l]+=v.T@np.stack([current[l,ready+h0] for h0 in range(1,9)],axis=1)
        eq((causal+np.eye(15))@L,response,atol=1.e-7)
        opt=a['opts'][sl];cue=a['cue'][sl];mem=r['mem'][sl];sim=r['sim'][sl]
        code=desc[0][1,sl]
        slopes=np.einsum('bi,mji->mbj',code,p)
        eq(slopes,beta[:,sl])
        sel=np.where(r['explore'][sl],r['draw'][sl],abs(slopes).argmax(2))
        eq(sel,r['port'][:,sl])
        m=(opt@mem[...,None])[...,0]
        phi=np.zeros((M,B,8,6));phi[...,0]=(opt@cue[...,None])[...,0]
        for j in range(3):phi[...,j+1]=m*sim[:,None]**j
        phi[...,4]=np.einsum('bi,mij,baj->mba',code,h.reshape(M,36,8),opt)
        allx=(x[0,sl]@opt.transpose(0,2,1));signal=allx[i,sel]
        phi[...,5]=signal*slopes[ms,i,sel,None]
        eq(features[:,sl],phi)
        score=np.einsum('mbai,mi->mba',phi,f)
        eq(score,logs['pred'][:,sl])
        hist=back[:,sl]
        hist[:,:,0]=1;hist[:,:,1]=current[:7,sl]
        for j in range(1,8):
            hist[:,:,j+1]=np.where(tick>=j,receipt[:7,tick-j],0)
        hist[3,:,2:9]=0
        design=np.repeat(hist[:,:,None,:],8,axis=2)
        design[:,:,:,9]=score[:7]*r['ctx'][sl,None]
        design[5,:,:,9]=design[5,:,:,9][:,np.arange(-1,7)]
        design[2,:,:,9:]=r['ctx'][sl,None,None]*phi[2]
        future=design@L[:,None]
        # The response difference test is equivalent to variance and ignores a common offset.
        variance=((future-future.mean(2,keepdims=True))**2).sum(2)
        hz=r['horizon'][:,sl].astype(int)-1
        eq(variance[[0,1,2,3,5,6]].max(2),np.take_along_axis(variance,hz[:7,:,None],axis=2)[[0,1,2,3,5,6],:,0])
        eq(hz[4],0);eq(hz[7]+1,r['delay'][sl])
        level=logs['future'][:,sl]
        eq(level[:7],np.take_along_axis(future,hz[:7,:,None,None],axis=-1)[...,0])
        # Rebuild Physics from receipts older than each origin, including those still pending.
        state=np.broadcast_to(current[7,sl,None],(64,8)).copy()
        for dt in range(1,8):
            old=np.zeros(B)
            for lag in range(1,8):
                pre=tick-lag
                old+=np.where((pre>=0)&(r['delay'][pre]==lag+dt),receipt[7,pre],0)
            mass=old[:,None]+score[7]*r['ctx'][sl,None]*(r['delay'][sl,None]==dt)
            temp=np.where(r['tone'][sl,None],1.8*np.tanh((state*.92+mass*.34)/1.8),state*.84+.3*mass)
            state=np.where(r['delay'][sl,None]>=dt,temp,state)
        eq(state,level[7])
        cost=score.copy()
        if t<END:cost[np.arange(M)!=6]-=2*(level-r['goal'][sl,None])[np.arange(M)!=6]**2
        j=r['choice'][:,sl]
        assert np.array_equal(cost.argmax(-1),j)
        bare=score[0]-phi[0,:,:,1:4]@f[0,1:4]
        if t<END:
            # Select once more after suppressing the visit.
            term=bare[:,:,None]*r['ctx'][sl,None,None]*L[0,9]
            hh=np.var(term-term[:,:1],axis=1).argmax(1)
            base=hist[0,:,:9]@L[0,:9]
            bare-=2*(base[i,hh,None]+term[i,:,hh]-r['goal'][sl,None])**2
        eq(bare.argmax(1),r['muted'][sl])
        common=phi[0,:,:,:5]@f[0,:5]
        eq((common[:,None]+f[0,5]*allx*slopes[0,:,:,None]).argmax(2),r['forced'][sl])
        feedback=paid[:,sl];actual=phi[ms,i,j]
        hist[:,:,9]=receipt[:7,sl];hist[1,:,9]=score[1,i,j[1]]*r['ctx'][sl]
        hist[2,:,9:]=actual[2]*r['ctx'][sl,None]
        def add(g,X,Y):
            z=np.column_stack([X,Y]);g+=z.T@z
        fast*=.8;ports*=.98;high*=.98
        for n in range(M):
            add(fast[n],actual[n],feedback[n])
            if pending is None:continue
            z,action,reward,port,reading,res=pending
            add(high[n],np.einsum('bi,bj->bij',z,action[n]).reshape(64,288),reward[n])
            for c in range(4):
                ok=port[n]==c
                add(ports[n,c],z[ok]*reading[n,ok,None],res[n,ok])
        pending=desc[1][1,sl],opt[i,j],feedback,sel,signal[ms,i,j],feedback-np.einsum('mbi,mi->mb',actual[:,:,:5],f[:,:5])
    print('verified',s,k,d,flush=True)
    return r,a,x[0],logs,receipt,beta,features,weights
if __name__=='__main__':audit(*job(int(sys.argv[1])))
