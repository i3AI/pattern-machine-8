"""Reconstruct the original worker, independent local fits, mechanism, actions and interventions."""
from score import *
prior=importlib.import_module('experiments.085.audit')
eq=prior.eq
validate=prior.validate
def solve(x,y):
    u=x.swapaxes(-1,-2)
    a=np.linalg.cholesky(u@x+np.eye(x.shape[-1]))
    return np.linalg.solve(a.swapaxes(-1,-2),np.linalg.solve(a,u@y))
def verify(s,k,d):
    r=read(s,k,d)
    prior.prior.read=lambda *args:r
    a,_,q,x,desc=prior.inputs(s,32,d)
    env=world(s,k,d)
    for key,value in env.items():eq(r[key],value)
    eq(r['times']//8,np.arange(640));eq(abs(r['polarity']),1)
    eq(r['motor'].T@r['motor'],np.eye(k));eq(np.linalg.norm(r['random'],axis=1),1)
    eq(r['mix']@r['mix'].T,np.eye(k))
    eq(r['need'],np.repeat([0,1,0],[2304,2048,1792]))
    eq(r['delay'],np.repeat([3,7,3],[1536,2048,2560]))
    eq(r['tone'],np.repeat([d,1-d,d],2048))
    eq(abs(r['goal']),np.repeat([.4,.85,0],[3072,2048,1024]))
    eq(np.ptp(r['goal'].reshape(-1,32),axis=1),0)
    args=desc,a['cue'],r['mem'],r['sim'],a['opts'],r['reward'],x[0],r['explore'],r['draw']
    original=prior87.act(*args,**prior87.world(s,k,d))
    z,due,paid=trajectories(r)
    out=[]
    for b in range(2):
        logs=act(*args,**env,blocked=b)
        for name,v in pack(logs).items():assert np.array_equal(v,r[name][b]),name
        for key in ['choice','port','issued','state','future','pred','cost','projection']:
            for i,j in [(5,0),(6,6),(7,7)]:eq(logs[key][i],original[key][j])
        eq(z[b],logs['state'])
        sub={name:(value[b] if name in pack_keys else value) for name,value in r.items()}
        verify_policy(a,desc,x,sub,k,b,logs,paid[b])
        out.append(logs)
    return r,a,x,out,due,paid
pack_keys={'choice','port','horizon','projection','pred','future','cmd','diag','muted','forced'}
def verify_policy(a,desc,x,r,k,blocked,logs,paid):
    t0=np.arange(N);receipt=paid*r['ctx']
    mass=np.stack([np.bincount(t0+r['delay'],v,minlength=N+1)[1:N+1] for v in receipt])
    z=logs['state'];eq(z[:,0],0)
    x0,x1,x2=z[:,:-1].transpose(2,0,1)
    eq(z[:,1:]-r['noise'],np.stack([np.where(r['tone'],1.8*np.tanh((.92*x0+.34*mass)/1.8),.84*x0+.3*mass),.68*x1-.38*mass,.5*x2+.9*mass],2))
    mix=r['mix'];panel=z@mix[:3]+r['extra']@mix[3:]
    eq(panel,logs['obs'])
    times=r['times'];cmd=r['cmd'];eq(np.linalg.norm(cmd,axis=2),1)
    physical=1.5*cmd@r['motor']
    if blocked:physical[:,:,:2]=0
    displaced=physical@mix
    seen=panel[:,:N].copy();seen[:5,times]+=displaced
    eq(logs['measured'][:,:N],seen)
    target=z[:,t0,r['need']].copy()
    target[:5,times]+=physical[:,np.arange(len(times)),r['need'][times]]
    eq(logs['cost'],(target-r['goal'])**2+r['distress'])
    eq(logs['issued'],(panel[:,:N]*r['projection'].repeat(B,1)).sum(-1))
    fast=np.zeros((M,7,7));high=np.zeros((M,289,289));ports=np.zeros((M,4,37,37))
    i=np.arange(B);ms=np.arange(M)[:,None];pending=None
    history=np.stack([np.ones_like(receipt)]+[np.pad(receipt,((0,0),(lag,0)))[:,:N] for lag in [1,2,3,4,5,6,7,0]],-1)
    w=np.zeros((M,k))
    for b,(row,L) in enumerate(zip(logs['fast'].transpose(1,0,2),logs['coeff'].transpose(1,0,2,3))):
        t=B*b;sl=slice(t,t+B);tick=t+i
        f,h,p=np.split(row,[6,294],axis=1);p=p.reshape(M,4,36)
        for g,v in [(fast,f),(high,h),(ports,p)]:validate(g,v)
        proj=r['projection'][:,b];eq(proj[-1],mix[r['need'][t]])
        if not t:eq(L,0);eq(proj[:7],0);eq(logs['alt'][:,0],0)
        else:
            ix=np.flatnonzero(t0+8<=t)[-320:];u=ix[-128:]
            assert u[-1]+8==t
            data=seen[:,u];goal=r['goal'][u]
            def update(v):
                err=np.einsum('mtk,mk->mt',data,v)-goal
                y=logs['cost'][:,u]
                v=v+solve(data*(2*err[:,:,None]),(y-err**2)[:,:,None])[:,:,0]
                return v/np.maximum(1,np.linalg.norm(v,axis=1,keepdims=True))
            eq(update(w),logs['w'][:,b],1.e-7)
            eq(update(w*0),logs['alt'][:,b])
            w=logs['w'][:,b];eq(proj[:7],w[:7])
            target_ix=ix[:,None]+np.arange(1,9)
            allobs=np.einsum('mtk,mk->mt',panel[:,ix[0]:t+1],proj)
            design=np.concatenate([history[:,ix],allobs[:,:len(ix),None]],2)
            co=solve(design,allobs[:,target_ix-ix[0]])
            eq(L,np.concatenate([co[:,:9],co[:,9:]*proj[:,:,None]],axis=1))
        # Fit directly to earlier executed commands rather than accumulated moments.
        prior_i=times<t
        maps=solve(cmd[:,prior_i],displaced[:,prior_i])
        eq(maps,logs['maps'][:,b])
        ix=np.flatnonzero((times>=t)&(times<t+B))
        if ix.size:
            tt=times[ix];goal=r['goal'][tt]
            approaching=panel[:5,tt]
            def slope(v):
                return 2*((approaching*v[:,None]).sum(2)-goal)[:,:,None]*v[:,None]
            slope0=slope(w[:5]);gap=slope0-slope(logs['alt'][:5,b])
            drive=gap.copy();drive[2]=slope0[2]
            y=drive@maps.swapaxes(1,2)
            y[3]=y[3][:,np.arange(-1,k-1)]
            norm=np.linalg.norm(y,axis=-1)
            unit=np.where(((norm<1.e-10)|(ix<2*k))[:,:,None],r['random'][ix],y/np.maximum(norm[:,:,None],1.e-10))
            unit[1]=r['random'][ix];unit[4]=r['motor'].T[r['need'][tt]]
            eq(cmd[:,ix],unit*r['polarity'][ix,None],1.e-6)
            shift=displaced[:,ix]
            def changes(v):
                loss=lambda sign:(((approaching+sign*shift)*v[:,None]).sum(2)-goal)**2
                return loss(1)-loss(-1)
            eq(r['diag'][:,ix,0],abs(changes(w[:5])-changes(logs['alt'][:5,b])))
            original=logs["state"][:5,tt,r['need'][tt]]
            eq(r['diag'][:,ix,1],abs((target[:5,tt]-goal)**2-(2*original-target[:5,tt]-goal)**2))
            eq(r['diag'][:,ix,2],np.square(cmd[:,ix]@maps-shift).sum(2))
            eq(r['diag'][:,ix,3],1.)
        opt=a['opts'][sl];cue=a['cue'][sl];mem=r['mem'][sl];sim=r['sim'][sl]
        code=desc[0][1,sl]
        slopes=np.einsum('bi,mji->mbj',code,p)
        sel=np.where(r['explore'][sl],r['draw'][sl],abs(slopes).argmax(2))
        eq(sel,r['port'][:,sl])
        m=(opt@mem[...,None])[...,0]
        phi=np.zeros((M,B,8,6));phi[...,0]=(opt@cue[...,None])[...,0]
        for j in range(3):phi[...,j+1]=m*sim[:,None]**j
        phi[...,4]=np.einsum('bi,mij,baj->mba',code,h.reshape(M,36,8),opt)
        allx=(x[0,sl]@opt.transpose(0,2,1));signal=allx[i,sel]
        phi[...,5]=signal*slopes[ms,i,sel,None]
        score=np.einsum('mbai,mi->mba',phi,f)
        eq(score,logs['pred'][:,sl])
        hz=np.argmax(np.abs(L[:,8]),1)
        eq(r['horizon'][:,sl],(hz[:,None]+1).repeat(B,1))
        full=np.concatenate([history[:,sl],panel[:,sl]],2)
        full[:,:,8]=0
        baseline=full@L
        future=baseline[ms,i,hz[:,None]][:,:,None]+score*r['ctx'][sl,None]*L[np.arange(M),8,hz][:,None,None]
        eq(future,logs['future'][:,sl])
        value=score.copy()
        if t<END:
            value-=2*(future-r['goal'][sl,None])**2
            value[6]=score[6]
        j=r['choice'][:,sl];eq(value.argmax(2),j)
        bare=score[0]-phi[0,:,:,1:4]@f[0,1:4]
        eq(bare.argmax(1),r['muted'][sl])
        common=phi[0,:,:,:5]@f[0,:5]
        eq((common[:,None]+f[0,5]*allx*slopes[0,:,:,None]).argmax(2),r['forced'][sl])
        feedback=paid[:,sl];actual=phi[ms,i,j]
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
if __name__=='__main__':verify(*job(int(sys.argv[1])))
