"""Independent trajectory and moment reconstruction. Exploratory forks never train."""
from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=5e-8,rtol=5e-8)
class Fit:
    def __init__(self,p,q,k=1):
        self.h=np.zeros((k,p+1,q))
        self.g=np.zeros((k,p+1,p+1))
        self.w=self.h.copy()
    def train(self,x,y):
        x=np.concatenate([np.ones_like(x[...,:1]),x],axis=-1)
        xt=x.swapaxes(1,2)
        self.h=.9*self.h+xt@y;self.g=.9*self.g+xt@x
        chol=np.linalg.cholesky(self.g+np.eye(self.g.shape[-1]))
        self.w=np.linalg.solve(chol.swapaxes(1,2),np.linalg.solve(chol,self.h))

def check_practice(a,x,y,r):
    p=a['u'].shape[1]; d=r['P'].shape[-1];u=a['u']
    diff=x[1:]-x[:-1]
    select=Fit(p,p)
    select.train(u[None,:384],diff[None,:384])
    left,values,right=np.linalg.svd(select.w[0,1:])
    truth=diff[384:768]@right.T
    pred=u[384:768]@select.w[0,1:]@right.T
    keep=(truth**2).sum(0)>((truth-pred)**2).sum(0)
    P=r['P']
    check(P@P.T,left[:,keep]@left[:,keep].T)
    check(np.abs(P[:,:sum(keep)].T@left[:,keep]),np.eye(sum(keep)))
    lower=Fit(d,p);reader=Fit(d,y.shape[-1])
    for t in range(768,C,32):
        j=slice(t,t+32)
        reader.train((x[j]@lower.w[0,1:].T)[None],y[None,j])
        lower.train((u[j]@P)[None],diff[None,j])
    check(r['B'],lower.w[0,1:]);check(r['reader'],reader.w[0])
    code=x[C-1:G+1]@r['B'].T
    v=u[C:]@P;history=np.column_stack((code[1:-1],code[:-2]))
    fit=Fit(3*d,d)
    fit.train(np.column_stack((history,v))[None],code[None,2:])
    check(np.vstack((r['f'],r['initial'])),fit.w[0])
    e=code[2:]-history@r['f'][1:]-r['f'][0]
    check(r['var'],max(1e-6,np.sum((e-v@r['initial'])**2)/len(e)/max(1,keep.sum())))
    return v,e

def trajectories(a,r,p,c):
    n=N+G;k=p//3
    cmd=np.concatenate((np.repeat(a['u'][:,None],M,axis=1),r['cmd']))
    assert not r['cmd'][:,7].any()
    assert np.linalg.norm(r['cmd'],axis=-1).max()<=.45*np.sqrt(a['goal'].shape[1])+1e-10
    seq=np.r_[np.zeros(G,int),a['setting']]
    z=np.zeros((n+1,M,p));z[0]=a['init']
    for j in range(n):
        z[j+1]=.99*z[j]+a['eps'][j]
        m=.9*z[j,:,:k] if c=='Drift' else 1.45*z[j,:,:k]-.72*z[j-1,:,:k]
        z[j+1,:,:k]=m+cmd[j]@a['maps'][seq[j],:,:k]+a['eps'][j,:k]
    x=z@a['sense']+a['nx'][:,None];y=z@a['panel']+a['ny'][:,None]
    t=r['ticks'];check(t,a['ticks']);check(x[G+t],r['x']);check(y[G+t+1],r['y'])
    v0,e0=check_practice(a,x[:,0],y[:,0],r)
    code=x[G-1:]@r['B'].T
    baseline=np.concatenate((code[1:-1],code[:-2]),2)@r['f'][1:]+r['f'][0]
    return baseline,code[2:]-baseline,r['cmd']@r['P'],y[G+1:],v0,e0,z[G-1:,0],x[G+T,0],code[T:T+2,0]

def candidates(r,e,v,v0,e0):
    # Chronological full designs recomputed independently, including pooled fits.
    d=v.shape[2]
    result=r['candidate']
    check(result[0],np.broadcast_to(r['initial'],result[0].shape))
    for l in range(1,N//32):
        i=slice(max(0,l*32-128),l*32)
        x=v[i,:4];y=e[i,:4]
        gram=np.einsum('tmi,tmj->mij',x,x);rhs=np.einsum('tmi,tmj->mij',x,y)
        xp=np.concatenate((v0,v[:l*32,4]));yp=np.concatenate((e0,e[:l*32,4]))
        chol=np.linalg.cholesky(np.concatenate((gram,(xp.T@xp)[None]))+np.eye(d))
        check(np.linalg.solve(chol.swapaxes(1,2),np.linalg.solve(chol,np.concatenate((rhs,(xp.T@yp)[None])))),result[l])

def verify(s,p,c):
    a=draw(s,p);r=load(s,p,c)
    assert (s,p,c)==(r['seed'],r['p'],r['c'])
    check(r['limits'],a['limits'])
    k=p//3;d=r['P'].shape[1]
    check(a['maps'][:,:,:k].swapaxes(-1,-2)@a['maps'][:,:,:k],np.tile(np.eye(k),(13,1,1)))
    baseline,e,v,y,v0,e0,z,x0,h0=trajectories(a,r,p,c)
    candidates(r,e,v,v0,e0)
    known=r['P'].T@(a['maps']@(a['sense']@r['B'].T))
    w=np.empty((N,M,d,d))
    w[:,3:5]=np.repeat(r['candidate'][:,3:],32,axis=0)
    w[:,5]=r['initial'];w[:,6]=known[a['setting']];w[:,7]=0
    sample={t:i for i,t in enumerate(r['ticks'])}
    prob=np.zeros((3,K));prob[:,0]=1
    bank=np.zeros((3,K,d,d));bank[:]=r['initial']
    slots=np.ones(3,int);use=np.zeros((3,K),int)
    idx=np.arange(3)
    alternate=np.empty((N,2,d,d))
    prior_v=histories(v[:,:3])
    prior_e=histories(e[:,:3])
    for l,cand in enumerate(r['candidate']):
        j=slice(l*32,l*32+32)
        if j.start==T:
            probes(a,c,r,known,bank[0],prob[0],z[T:T+2],x0,h0,v[T-8:T,0],e[T-8:T,0])
        corrected,coefs=mixture(r['initial'],bank,prior_v[j],prior_e[j])
        check(coefs[:,:2],r['weights'][j])
        err=e[j,:3,None]-np.einsum('tmi,mkij->tmkj',v[j,:3],bank)
        loss=(err**2).sum(3)
        new=((e[j,:3]-np.einsum('tmi,mij->tmj',v[j,:3],cand[:3]))**2).sum(2)
        valid=np.arange(K)<slots[:,None]
        for t in range(j.start,j.stop):
            if t in sample:check(prob,r['prob'][sample[t]])
            sel=np.argmax(prob,axis=1)
            assert np.array_equal(sel,r['selected'][t]),(s,t,sel)
            use[idx,sel]+=1
            w[t,:3]=bank[idx,sel]
            penalty=loss[t-j.start]/(2*r['var'])
            likelihood=np.exp(np.where(valid,np.min(np.where(valid,penalty,np.inf),1)[:,None]-penalty,-np.inf))
            prob*=likelihood
            prob=.9*prob/prob.sum(1,keepdims=True)+.1*valid/slots[:,None]
        alternate[j,0]=w[j,0]
        alternate[j,1]=corrected[:,2]
        w[j,:2]=corrected[:,:2]
        for m,capacity in enumerate((6,6,6)):
            gain=loss[:,m,:slots[m]]-new[:,m,None]
            # t-like margin using sums and norm of centered differences.
            test=np.all(gain.sum(0)>2*np.linalg.norm(gain-gain.mean(0),axis=0)*np.sqrt(32/31))
            if l==0 or not test:
                assert r['admitted'][l,m]==-1
                continue
            dest=slots[m] if slots[m]<capacity else use[m,:capacity].argmin()
            assert dest==r['admitted'][l,m],(l,m,dest)
            slots[m]=min(capacity,slots[m]+1)
            use[m,dest]=0;bank[m,dest]=cand[m]
            if slots[m]>1:
                prob[m,:slots[m]]=.1/(slots[m]-1)
                prob[m,dest]=.9
    reader=r['reader'];goal=a['goal'][:,None]
    def action(base,effect,request):
        error=request-base@reader[1:]-reader[0]
        delta=np.einsum('...j,...ij->...i',error@reader[1:].T,effect)@r['P'].T
        delta*=.45*np.minimum(1,np.sqrt(goal.shape[-1]/np.maximum(1e-15,(delta**2).sum(-1,keepdims=True))))

        return delta
    check(action(baseline,w,goal),r['cmd'])
    pred=(baseline+np.einsum('tmi,tmij->tmj',v,w))@reader[1:]+reader[0]
    pred[:,7]=0
    check(pred[r['ticks']],r['pred'])
    energy=(r['cmd']**2).sum(-1)/goal.shape[-1]
    check(np.stack([((y-goal)**2).mean(2)+.05*energy,((pred-y)**2).mean(2),energy],-1),r['loss'])
    ids=[0,2];trial=action(baseline[:,ids],alternate,goal)
    def fork(u,effects):
        diff=u-r['cmd'][:,ids]
        actual=y[:,ids].copy()
        for letter in range(9):
            q=a['setting']==letter
            actual[q]+=(diff[q]@a['maps'][letter])@a['panel']
        cost=((actual-goal)**2).mean(-1)+.05*(u**2).sum(-1)/goal.shape[-1]
        matched=(baseline[:,ids]+np.einsum('tmi,tmij->tmj',v[:,ids],effects))@reader[1:]+reader[0]
        mse=((matched-y[:,ids])**2).mean(-1)
        return np.stack([cost,mse],axis=-1)
    check(fork(r['cmd'][:,ids],w[:,ids]),r['loss'][:,ids,:2])
    np.savez_compressed(BASE/'diagnostic'/path(s,p,c).name,alternative=fork(trial,alternate))

def histories(data):
    # The last 8 resolved transitions, in order. Zero padding at entry.
    x=np.concatenate([np.zeros_like(data[:8]),data])
    return np.stack([x[i:i+len(data)] for i in range(8)],axis=2)

def solve(gram,b):
    l=np.linalg.cholesky(gram+np.eye(gram.shape[-1]))
    return np.linalg.solve(l.swapaxes(-1,-2),np.linalg.solve(l,b))

def mixture(initial,bank,v,e):
    delta=bank-initial[...,None,:,:]
    # Vector sufficient statistics. Clip the signed estimates and independently
    # compute the simplex projection by removing negative coefficients.
    features=np.einsum('tmli,mkij->tmklj',v,delta)
    residual=e-v@initial
    coefficients=solve(np.einsum('tmklj,tmrlj->tmkr',features,features),
                       np.einsum('tmklj,tmlj->tmk',features,residual)[...,None])[...,0]
    q=coefficients[:,1]
    good=q>0
    for _ in range(6):
        shift=np.maximum(0,((q*good).sum(1)-1)/np.maximum(1,good.sum(1)))
        good=q>shift[:,None]
    coef=np.clip(coefficients,-1,1)
    coef[:,1]=np.maximum(0,q-shift[:,None])
    return initial+np.einsum('tmk,mkij->tmij',coef,delta),coef

def probes(a,c,r,known,bank,prob,state,x,h,v0,e0):
    # Rebuild trajectories from recorded commands, without using issued weights.
    k=r['P'].shape[0]//3
    assert (a['setting'][:T]<4).all()
    for j in range(4,8):
        check(a['maps'][j],a['maps'][0]+sum(a['maps']['BCD'.index(ch)+1]-a['maps'][0] for ch in LABELS[j]))
    reader=r['reader'];P=r['P'];f=r['f']
    for b in range(2):
        for g in range(4):
            which=(4 if b==0 else 9)+g
            u=r['probe_cmd'][b,g]
            z=np.empty((34,L,len(x)));z[:2]=state[:,None]
            for j in range(32):
                z[j+2]=.99*z[j+1]
                z[j+2,:,:k]=.9*z[j+1,:,:k] if c=='Drift' else 1.45*z[j+1,:,:k]-.72*z[j,:,:k]
                z[j+2]+=u[j]@a['maps'][which]+a['pe'][g,j]
            sensed=z[2:]@a['sense']+a['px'][g,:,None]
            check(r['probe_x'][b,g,0],np.tile(x,(L,1)));check(sensed[:-1],r['probe_x'][b,g,1:])
            code=np.concatenate((np.repeat(h[:,None],L,1),sensed@r['B'].T))
            base=np.concatenate((code[1:-1],code[:-2]),2)@f[1:]+f[0]
            v=u@P
            hist=lambda before,after:histories(np.concatenate((np.repeat(before[:,None],L,1),after)))[8:]
            vh=hist(v0,v);eh=hist(e0,code[2:]-base)
            init=np.stack([r['initial'],r['initial'],known[0]])
            saved=np.stack([bank,bank,np.concatenate((known[1:4],np.repeat(known[0:1],3,0)))])
            methods=[0,1,4]
            mix,coefs=mixture(init,saved,vh[:,methods],eh[:,methods])
            check(coefs,r['probe_weights'][b,g])
            q=prob.copy();sel=[]
            for j in range(32):
                check(q,r['probe_prob'][b,g,j])
                sel.append(bank[q.argmax()])
                err=code[j+2,2]-base[j,2]-v[j,2]@bank
                loss=(err**2).sum(1)
                q=q*np.exp(np.where(q>0,(loss[q>0].min()-loss)/(2*r['var']),-np.inf))
                q=.9*q/q.sum()+.1*(prob>0)/np.count_nonzero(prob)
            xx=vh[:,3]
            xt=xx.swapaxes(-1,-2)
            direct=init[0]+solve(xt@xx,xt@(eh[:,3]-xx@init[0]))
            response=np.stack([mix[:,0],mix[:,1],np.stack(sel),direct,mix[:,2],np.repeat(known[None,which],32,axis=0),np.zeros_like(direct)],1)
            goal=a['pg'][g,:,None]
            err=goal-base@reader[1:]-reader[0]
            step=np.einsum('tmi,tmji->tmj',err@reader[1:].T,response)@P.T
            step*=.45*np.minimum(1,np.sqrt(goal.shape[-1]/np.maximum(1e-18,(step*step).sum(2,keepdims=True))))
            check(step,u)
            pred=(base+np.einsum('tmi,tmij->tmj',v,response))@reader[1:]+reader[0]
            pred[:,-1]=0
            y=z[2:]@a['panel']+a['py'][g,:,None]
            check(y,r['probe_y'][b,g]);check(pred,r['probe_pred'][b,g])
            energy=(step**2).sum(2)/goal.shape[-1]
            check(np.stack([((y-goal)**2).mean(2)+.05*energy,((pred-y)**2).mean(2),energy],-1),r['probe_loss'][b,g])
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for s in SEEDS:verify(s,p,c)
    print(p,c,'independent reconstruction passed',flush=True)
