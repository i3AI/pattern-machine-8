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
    assert not cmd[G+64:G+128].any() and not r['cmd'][:,7].any()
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
    return baseline,code[2:]-baseline,r['cmd']@r['P'],y[G+1:],v0,e0,z[G+1:,0]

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
    check(a['maps'][:,:,:k].swapaxes(-1,-2)@a['maps'][:,:,:k],np.tile(np.eye(k),(4,1,1)))
    baseline,e,v,y,v0,e0,z=trajectories(a,r,p,c)
    candidates(r,e,v,v0,e0)
    known=r['P'].T@(a['maps']@(a['sense']@r['B'].T))
    w=np.empty((N,M,d,d))
    w[:,3:5]=np.repeat(r['candidate'][:,3:],32,axis=0)
    w[:,5]=r['initial'];w[:,6]=known[a['setting']];w[:,7]=0
    sample={t:i for i,t in enumerate(r['ticks'])}
    prob=np.zeros((3,K));prob[:,0]=1
    bank=np.zeros((3,K,d,d));bank[:,0]=r['initial']
    slots=np.ones(3,int);use=np.zeros((3,K),int)
    idx=np.arange(3)
    for l,cand in enumerate(r['candidate']):
        j=slice(l*32,l*32+32)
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
        for m,capacity in enumerate((6,1,6)):
            gain=loss[:,m,:slots[m]]-new[:,m,None]
            # t-like margin using sums and norm of centered differences.
            test=np.all(gain.sum(0)>2*np.linalg.norm(gain-gain.mean(0),axis=0)*np.sqrt(32/31))
            if l==0 or (m!=2 and not test):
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
        delta[64:128]=0
        return delta
    check(action(baseline,w,goal),r['cmd'])
    pred=(baseline+np.einsum('tmi,tmij->tmj',v,w))@reader[1:]+reader[0]
    pred[:,7]=0
    check(pred[r['ticks']],r['pred'])
    energy=(r['cmd']**2).sum(-1)/goal.shape[-1]
    check(np.stack([((y-goal)**2).mean(2)+.05*energy,((pred-y)**2).mean(2),energy],-1),r['loss'])
    alt=action(baseline[:,0],r['candidate'][:,0].repeat(32,axis=0),goal[:,0])
    check(alt[r['ticks']],r['altcmd'])
    change=np.empty_like(z)
    for l in range(4):
        j=a['setting']==l
        change[j]=(alt[j]-r['cmd'][j,0])@a['maps'][l]
    panel=(z+change)@a['panel']+a['ny'][G+1:]
    check(panel[r['ticks']],r['alt'])
    check(((panel-goal[:,0])**2).mean(1)+.05*(alt**2).sum(1)/goal.shape[-1],r['fork'])
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for s in SEEDS:verify(s,p,c)
    print(p,c,'independent replay passed',flush=True)
