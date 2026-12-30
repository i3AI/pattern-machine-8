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
    for label,v in env.items():eq(v,r[label])
    t0=np.arange(N)
    eq(r['need'],np.repeat([0,1,0],[2304,2048,1792]))
    eq(r['delay'],np.repeat([3,7,3],[1536,2048,2560]))
    eq(r['tone'],np.repeat([d,1-d,d],2048))
    eq(abs(r['goal']),np.repeat([.4,.85,0],[3072,2048,1024]))
    eq(np.ptp(r['goal'].reshape(-1,32),axis=1),0)
    mix=r['mix'];eq(mix@mix.T,np.eye(k))
    paid=r['reward'][t0,r['choice']];receipt=paid*r['ctx']
    mass=np.stack([np.bincount(t0+r['delay'],v,minlength=N+1)[1:N+1] for v in receipt])
    z=r['state'];eq(z[:,0],0)
    x0,x1,x2=z[:,:-1].transpose(2,0,1)
    eq(z[:,1:]-r['noise'],np.stack([np.where(r['tone'],1.8*np.tanh((.92*x0+.34*mass)/1.8),.84*x0+.3*mass),.68*x1-.38*mass,.5*x2+.9*mass],2))
    panel=z@mix[:3]+r['extra']@mix[3:]
    current=z[:,t0,r['need']]
    eq(r['cost'],(current-r['goal'])**2+r['distress'])
    eq(r['issued'],(panel[:,:N]*r['projection'].repeat(B,1)).sum(-1))
    logs=act(desc,a['cue'],r['mem'],r['sim'],a['opts'],r['reward'],x[0],r['explore'],r['draw'],**env)
    for name,v in logs.items():
        if name+'_sha' in r:assert np.array_equal(digest(v),r[name+'_sha'])
        if name in ('future','pred'):v=v[np.arange(M)[:,None],t0,r['choice']]
        if name in r:assert np.array_equal(v,r[name]),name
    eq(panel,logs['obs'])
    original=prior85.simulate(desc,a['cue'],r['mem'],r['sim'],a['opts'],r['reward'],x[0],r['explore'],r['draw'])[0]
    for label in ('choice','port','pred'):
        eq(original[label][1],r['pred'][6,:] if label=='pred' else logs[label][6])
    fast=np.zeros((M,7,7));high=np.zeros((M,289,289));ports=np.zeros((M,4,37,37))
    i=np.arange(B);ms=np.arange(M)[:,None];pending=None
    history=np.stack([np.ones_like(receipt)]+[np.pad(receipt,((0,0),(lag,0)))[:,:N] for lag in [1,2,3,4,5,6,7,0]],-1)
    flip=np.zeros(N,bool)
    w=np.zeros((M,k))
    for b,(row,L) in enumerate(zip(logs['fast'].transpose(1,0,2),logs['coeff'].transpose(1,0,2,3))):
        t=B*b;sl=slice(t,t+B);tick=t+i
        f,h,p=np.split(row,[6,294],axis=1);p=p.reshape(M,4,36)
        for g,v in [(fast,f),(high,h),(ports,p)]:validate(g,v)
        proj=r['projection'][:,b];eq(proj[-1],mix[r['need'][t]])
        if not t:eq(L,0);eq(proj[:7],0)
        else:
            ix=np.flatnonzero(t0+8<=t)[-320:];u=ix[-128:]
            assert u[-1]+8==t
            data=panel[:,u];goal=r['goal'][u]
            y=r['cost'][:,u].copy()
            y[5]=r['cost'][5,np.r_[u[-(len(u)//2):],u[:len(u)-len(u)//2]]]
            err=np.einsum('mtk,mk->mt',data,w)-goal
            w+=solve(data*(2*err[:,:,None]),(y-err**2)[:,:,None])[:,:,0]
            w/=np.maximum(1,np.linalg.norm(w,axis=1,keepdims=True))
            eq(w,r['w'][:,b],2.e-6)
            w=r['w'][:,b].copy()
            eq(proj[[0,1,2,5,6]],w[[0,1,2,5,6]])
            est=data[0]@w[0]
            loss=lambda sign:np.square((sign*est-goal)**2-y[0]).sum()
            flip[sl]=loss(-1)<loss(1)
            target=ix[:,None]+np.arange(1,9)
            raw=np.concatenate([history[:,ix],panel[:,ix]],2)
            cc=solve(panel[3,ix],panel[3,ix+1])
            pred=panel[3,ix]@cc
            eq(np.linalg.norm(pred@proj[3]),np.linalg.svd(pred,compute_uv=False)[0])
            slopes=solve(raw[4],panel[4,target].reshape(len(ix),8*k))[8].reshape(8,k)
            eq(abs(slopes@proj[4]).max(),np.linalg.norm(slopes,axis=1).max())
            assert np.all((proj[3:5]*w[3:5]).sum(-1)>=0)
            allobs=np.einsum('mtk,mk->mt',panel[:,ix[0]:t+1],proj)
            allobs[1]=r['issued'][1,ix[0]:t+1]
            design=np.concatenate([history[:,ix],allobs[:,:len(ix),None]],2)
            targets=allobs[:,target-ix[0]]
            small=solve(design,targets)
            ref=np.concatenate([small[:,:9],small[:,9:]*proj[:,:,None]],axis=1)
            wide=solve(raw[2],panel[2,target].reshape(len(ix),-1))
            ref[2]=wide.reshape(9+k,8,k)@proj[2]
            eq(L,ref)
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
    return r,logs,a,x,flip,mass
if __name__=='__main__':verify(*job(int(sys.argv[1])))
