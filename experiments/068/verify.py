"""Independent reconstruction from primitive draws and archived motor trajectories."""
from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=2e-9,rtol=2e-9)
class Fit:
    def __init__(self,p,d,k=2):
        self.g=np.zeros((k,p+1,p+1));self.h=np.zeros((k,p+1,d));self.w=self.h.copy()
    def learn(self,x,y):
        x=np.concatenate((np.ones_like(x[...,:1]),x),axis=-1)
        self.g=.9*self.g+x.swapaxes(1,2)@x
        self.h=.9*self.h+x.swapaxes(1,2)@y
        chol=np.linalg.cholesky(self.g+np.eye(x.shape[-1]))
        self.w=np.linalg.solve(chol.swapaxes(1,2),np.linalg.solve(chol,self.h))
from counter import get
def validate(commands,targets,gain,basis):
    # Independently refit and compare retained subspaces without relying on SVD signs.
    fit=Fit(commands.shape[-1],targets.shape[-1],1)
    fit.learn(commands[None,:384],targets[None,:384])
    coef=fit.w[0,1:]
    l,s,v=np.linalg.svd(coef,full_matrices=False)
    held=targets[384:]@v.T
    alt=commands[384:]@coef@v.T
    benefits=(held**2).mean(0)-((held-alt)**2).mean(0)
    check(gain,benefits)
    b=l[:,benefits>0]
    check(b@b.T,basis@basis.T)
    check(np.abs(b.T@basis[:,:b.shape[1]]),np.eye(b.shape[1]))
def verify(s,p,c,fixed):
    r=(get if fixed else load)(s,p,c)
    a=draw(s,p)
    assert (s,p,c)==(r['seed'],r['p'],r['c'])
    assert a['active'].sum()==2*(2+(s-86800)%3)
    mask=a['mask'];gap=~mask.all(1)
    assert mask[:G].all() and np.all(mask[gap].sum(1)==p//2)
    offsets=np.flatnonzero(gap).reshape(-1,8)-np.arange(G,N,32)[:,None]
    assert offsets.min()>=8 and offsets.max()<=30 and np.all(np.diff(offsets,axis=1)==1)
    u=np.concatenate((np.repeat(a['practice'][:,None],K,axis=1),r['cmd']))
    z=np.zeros((N+1,K,p))
    z[0]=a['init']
    k=int(a['active'].sum())
    for t in range(N):
        z[t+1]=.99*z[t]+a['eps'][t]
        drift=(c=='Drift') if t<S or t>=H else (c=='Ring')
        z[t+1,:,:k]=( .90*z[t,:,:k] if drift else 1.45*z[t,:,:k]-.72*z[t-1,:,:k])+a['eps'][t,:k]+u[t]@a['motor'][:,:k]
    m,q=a['maps'];check(m@m.T,np.eye(p));check(q@q.T,np.eye(p))
    check(q[k:],m[k:])
    check(q[:k]@m[:k].T+m[:k]@q[:k].T,np.zeros((k,k)))
    x=z@m;test=a['test']@m
    if not fixed:
        x[L:H]=z[L:H]@q;test[L:H]=a['test'][L:H]@q
    x+=a['nx'][:,None];test+=a['nt']
    y=(z@a['panel']+a['ny'][:,None]).reshape(N+1,K,2,4)
    targets=(a['test']@a['panel']).reshape(N+1,2,4)
    P=r['basis']
    validate(a['practice'][:D],np.diff(x[:D+1,0],axis=0),r['gain'],P[0])
    validate(a['practice'][:D],np.diff(y[:D+1,0,0],axis=0),r['benefit'],P[1])
    width=sum(r['gain']>0)
    check(P[2,:,:width],a['random'][:,:width]);assert not P[2,:,width:].any()
    check(P[3],np.eye(p));check(P[4],np.eye(p));check(P[5],a['motor']);assert not P[6].any()
    e=np.mean((y[G+1:]-a['goal'][G:,None])**2,axis=3)
    energy=(r['cmd']**2).sum(2)/160
    check(np.stack((e[:,:,0],e[:,:,1],e.mean(2)),2)+energy[:,:,None],r['loss'][:,:,:3])
    check(energy,r['loss'][:,:,5])
    at={t:i for i,t in enumerate(r['ticks'])};check(r['ticks'],a['ticks'])
    reader=[Fit(p,4,K),Fit(p,4,K)]
    lower=Fit(p,p,K);time=Fit(3,1,K*p)
    h=np.zeros((K,p,3))
    for t in range(D,N,32):
        j=slice(t,t+32)
        b=lower.w[:,1:]
        v=np.einsum('tmi,mij->tmj',u[j],P)
        measured=x[j]*mask[j,None]
        part=np.einsum('tmj,mij->tmi',measured,b);part[:,4]=measured[:,4]
        history=np.empty((32,K,p,3));coded=np.empty_like(part)
        for i in range(32):
            history[i]=h
            coef=time.w.reshape(K,p,4)
            forecast=(coef[:,:,0]+(h*coef[:,:,1:]).sum(2)).clip(-4,4)
            coded[i]=part[i] if not gap[t+i] else ((part[i]+forecast)/2).clip(-4,4)
            if t+i in at:
                ix=at[t+i]
                for name,data in [('forecast',forecast),('x',measured[i]),('y',y[t+i]),('code',coded[i])]:check(data,r[name][ix])
            action=v[i].copy();action[4]=action[4]@b[4]
            h=np.stack((coded[i],h[:,:,0],action),axis=-1)
        def read(q):return np.stack([f.w[:,0]+np.einsum('tmi,mij->tmj',q,f.w[:,1:]) for f in reader],axis=2)
        pred=read(coded)
        if t>=G:
            matched=np.einsum('tj,mij->tmi',test[j],b);matched[:,4]=test[j]
            common=read(matched)
            check(np.mean((common-targets[j,None])**2,axis=3),r['loss'][t-G:t-G+32,:,3:5])
            for i in range(32):
                if t+i in at:
                    check(common[i],r['common'][at[t+i]]);check(pred[i],r['pred'][at[t+i]])
            errors=a['goal'][j,None]-pred
            motors=sum(np.einsum('tmj,mij->tmi',errors[:,:,l],reader[l].w[:,1:]) for l in range(1+int(J<=t<T)))
            drive=np.einsum('tmj,mij->tmi',motors,P)
            drive[:,4]=motors[:,4]@b[4].T
            scale=np.minimum(1,np.sqrt(8/np.maximum(1e-16,np.sum(drive**2,axis=2))))
            check(.45*drive*scale[:,:,None],u[j])
        if t<G or t==E:
            l=int(t==E)
            labels=y[j,:,l].copy();labels[:,6]=0
            reader[l].learn(coded.swapaxes(0,1),labels.swapaxes(0,1))
        good=~gap[j]
        ids=np.flatnonzero(good & ~gap[t+1:t+33])
        lower.learn(v[ids].swapaxes(0,1),np.diff(x[t:t+33],axis=0)[ids].swapaxes(0,1))
        ids=np.flatnonzero(np.convolve(good.astype(int),np.ones(3),'valid')==3)+2
        time.learn(history[ids].transpose(1,2,0,3).reshape(K*p,-1,3),coded[ids].transpose(1,2,0).reshape(K*p,-1,1))
    check(r['reader'],np.stack([f.w for f in reader],axis=1))
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for fixed in [False,True]:
        for s in SEEDS:verify(s,p,c,fixed)
        print(p,c,fixed,'verified',flush=True)
