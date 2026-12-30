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
        a=np.column_stack([x,np.ones(len(x))])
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


def verify(seed,N,c,release=False):
    a=load(seed,N,c)
    if release:
        from release import dest
        with np.load(dest(seed,N,c)) as record:
            for key,val in record.items():
                a[key][:,2]=val
    else:
        assert np.all(a['coeff'][1:,2]==0) and np.all(a['power'][:,2]==0)
    x,mask,gain,goal,cmd,eta,noise,change,axes,w=inputs(seed,N,c)
    check(change,a['change']);check(np.sort(change),np.repeat(CHANGES,N//3))
    check(axes,a['axes']);check(goal[-1],a['goal']);check(mask.sum(-1),6)
    assert np.all(np.ptp(a['goal'][:G],axis=1)==0)
    assert np.all(np.ptp(a['goal'][G:],axis=1)>0)
    assert all(np.any(axes[0,i]!=axes[1,i]) for i in range(N))
    u=a['teachers']
    _,out=trajectory(w,u.swapaxes(0,1),gain[:-1].swapaxes(0,1),noise[0],eta[:-1].swapaxes(0,1))
    y=out.swapaxes(0,1)
    previous=np.zeros_like(y)
    previous[:,1:]=y[:,:-1]
    early=np.empty_like(y)
    z=np.zeros((N,D+1,6))
    level,enc,temporal,back,revise=[AuditBank(N,p,q) for p,q in [(6,6),(18,6),(6,6),(6,18),(18,6)]]
    for t in range(0,D,B):
        j=slice(t,t+B)
        h=np.concatenate([z[:,t:t+1],enc(x[:,t:t+B-1])],axis=1)
        pred=temporal(h)
        delta=np.where(mask[:,j],x[:,j]-back(pred),0)
        early[:,j]=pred+revise(delta)
        b=level(previous[:,j])
        check(u[:,j],choose(early[:,j],b,goal[:-1,j]) if t else cmd[:-1])
        whole=enc(x[:,j])
        z[:,t+1:t+B+1]=whole
        temporal.put(h,whole)
        back.put(whole,x[:,j])
        revise.put(delta,whole-pred)
        level.put(previous[:,j],y[:,j]-u[:,j]*whole)
        enc.put(x[:,j],np.where(u[:,j]==0,whole,(y[:,j]-b)*u[:,j]))
    check(a['early'],early[:,TIMES])
    check(a['sourceCost'],((y-goal[:-1])**2).mean(2))
    z=z[:,1:]
    check(z[:,TIMES],a['complete'])
    target=np.zeros((N,N))
    target[~np.eye(N,dtype=bool)]=1/(N-1)
    corr=np.zeros((5,N,6,6))
    free=AuditBank(N,6,6)
    free.w[:,:-1]=np.eye(6)
    msg=np.zeros((D,K,6))
    full=np.zeros_like(msg)
    delayed=np.zeros((N,D+13,6))
    eye=np.tile(np.eye(6),(N,1,1))
    # For each constrained fit Q check orthogonality and that Q^T C is
    # positive semidefinite and symmetric, the polar optimum. No second SVD.
    for i,coef in enumerate(a['coeff']):
        j=slice(i*B,(i+1)*B)
        for m in range(5):
            intercept=coef[m,:,0]
            q=coef[m,:,1:]
            if m==2 and release and i*B<=G:
                check(coef[2],coef[0])
            elif m==2:
                check(q,free.w[:,:-1]);check(intercept,free.w[:,-1])
            else:
                check(intercept,0);check(q.transpose(0,2,1)@q,eye)
                if not i or m==3:check(q,eye)
                elif m==1 and i*B>G:check(q,a['coeff'][G//B,1,:,1:])
                else:
                    mat=q.transpose(0,2,1)@(corr[m]+.1*a['coeff'][i-1,m,:,1:])
                    check(mat,mat.transpose(0,2,1))
                    assert np.linalg.eigvalsh(mat).min()>-1e-9
            spoken=z[:,j]@q+intercept[:,None]
            full[j,m]=spoken.mean(0)
            msg[j,m]=(early[:,j]@q+intercept[:,None]).mean(0)
            peers=np.einsum('ij,jkl->ikl',target,spoken)
            if m==2:free.put(z[:,j],peers)
            if m==4:
                delayed[:,i*B+13:(i+1)*B+13]=peers
                peers=delayed[:,j]
            corr[m]=.9*corr[m]+z[:,j].transpose(0,2,1)@peers
    for val in (full,msg):
        val[:,5:]=val[:,0:1]
        val[G:,5:7]=0
    check(a['msg'],msg[TIMES]);check(a['full'],full[TIMES])
    check(a['power'],np.mean(full**2,axis=2))
    gain_r=np.tile(gain[-1,:,None],(1,K,1))
    gain_r[G:,-1]*=-1
    u=a['action']
    state,y=trajectory(1-w,u,gain_r,noise[1],eta[-1,:,None])
    check(y,a['y']);check(state[TIMES],a['state'])
    check(u[:,7],u[:,0]);check(y[:G,7],y[:G,0])
    check(u[:G,1],u[:G,0]);check(u[:G,5],u[:G,0]);check(u[:G,6],u[:G,0])
    b,s=np.empty_like(y),np.empty_like(y)
    visible=y.copy()
    visible[G:]=np.nan
    prior=np.zeros_like(y)
    prior[1:G+1]=visible[:G]
    for k in range(K):
        base,reader=AuditFit(6,6),AuditFit(6,6)
        for t in range(0,D,B):
            j=slice(t,t+B)
            b[j,k]=base(prior[j,k])
            s[j,k]=reader(msg[j,k])
            if t>=G:continue
            estimate=reader(full[j,k])
            action=u[j,k]
            base.update(prior[j,k],visible[j,k]-action*estimate)
            reader.update(full[j,k],np.where(action==0,estimate,action*(visible[j,k]-b[j,k])))
    check(b[TIMES],a['base']);check(s[TIMES],a['slope']);check(s[:,0],s[:,7])
    pick=choose(s,b,a['goal'][:,None])
    pick[:B]=cmd[-1,:,None]
    pick[G:,6]=0
    check(u,pick)
    plus,minus=[physical(1-w,state,gain_r*i,noise[1].swapaxes(1,2),eta[-1,:,None])[1] for i in [1,-1]]
    check(plus[TIMES],a['plus']);check(minus[TIMES],a['minus'])
    check(a['cost'],np.mean((y-goal[-1,:,None])**2,-1))
    err=(s-(plus-minus)/2)**2
    check(a['effect'],err.mean(-1))
    check(a['both'],(err+(b-(plus+minus)/2)**2).mean(-1))

if __name__=='__main__':
    i=int(sys.argv[1]);N,c=WIDTHS[i//2],CASES[i%2]
    for seed in SEEDS:verify(seed,N,c,len(sys.argv)>2)
    print(c,N,'all verified')
