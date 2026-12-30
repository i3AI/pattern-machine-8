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
        a=np.column_stack([x,np.ones(B)])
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


def rebuild(a,x,mask,intercepts=None):
    n,p=a['act'].shape[-1],x.shape[-1]
    y=a['y'].copy()
    # Refuse access even to the prior outcome after it becomes unavailable.
    y[1,G:]=np.nan
    prev=np.zeros_like(y)
    prev[:,1:]=y[:,:-1]
    prev[1,G+1:]=0
    check(prev[:,TIMES],a['previous'])
    slopes=np.empty_like(y)
    b=np.empty_like(y)
    expected=np.empty((D,6,p))
    for i,col in enumerate([0,1,2,3,4,8]):
        src=2 if col==8 else col
        enc,time,back,correct,relay,source,target=[AuditFit(aa,bb) for aa,bb in
                [(p,n),(n,n),(n,p),(p,n),(n,n),(n,n),(n,n)]]
        last=np.zeros(n)
        for t in range(0,D,B):
            j=slice(t,t+B)
            h=np.vstack([last,enc(x[t:t+B-1])])
            f=time(h)
            expected[j,i]=back(f)
            err=np.where(mask[j],x[j]-expected[j,i],0)
            early=f+correct(err)
            slopes[0,j,col]=early
            slopes[1,j,col]=relay(early)
            b[0,j,col]=source(prev[0,j,src])
            b[1,j,col]=target(prev[1,j,src])
            if t==G and intercepts is not None and col<4:intercepts.append(relay(np.zeros(n)))
            if col==0:
                for k in (5,6,7):
                    slopes[0,j,k]=early
                    slopes[1,j,k]=relay(early if k!=7 else np.zeros_like(early))
                    b[0,j,k]=source(prev[0,j,k])
                    b[1,j,k]=target(prev[1,j,k])
            z=enc(x[j])
            last=z[-1]
            if col==4 and t>=G:continue
            time.update(h,z)
            back.update(z,x[j])
            correct.update(err,z-f)
            for r,code,net,base in [(0,x[j],enc,source),(1,z,relay,target)]:
                if r==1 and t>=G:continue
                u=a['act'][r,j,src].astype(float)
                obs=y[r,j,src]
                delta=obs-b[r,j,col]
                q=u*delta
                if col==1:
                    estimate=net(code)
                    obs=obs-u*estimate
                    q=np.where(u==0,estimate,q)
                if col in (3,8) and t:
                    g=a['greedy'][r,j,src]
                    q=delta*(u-.75*g)/np.where(g==0,.25,7/16)
                net.update(code,q)
                base.update(prev[r,j,src],obs)
    check(expected[TIMES],a['expected'])
    check(slopes[:,TIMES],a['slope'])
    check(b[:,TIMES],a['base'])
    return b,slopes


def verify(seed,d,c):
    a=load(seed,d,c)
    assert int(a['seed'])==seed
    x,mask,goal,rand,explore,gain,eps,eta,ix=inputs(seed,d,c)
    check(goal,a['goal'])
    check(mask.sum(1),2*d)
    check(mask[TIMES],a['mask'])
    check(x[TIMES],a['x'])
    check(a['y'][:,:G,4],a['y'][:,:G,0])
    check(a['y'][:,:,2],a['y'][:,:,8])
    check(a['y'][0,:,0],a['y'][0,:,7])
    assert not explore[1,G:].any()
    b,s=rebuild(a,x,mask)
    options=np.array([0,1,-1])
    e=b-goal[:,:,None]
    g=options[np.stack([e**2,(e+s)**2,(e-s)**2]).argmin(0)]
    check(a['greedy'],g)
    u=g.copy()
    for j in [2,3]:u[:,:,j]=np.where(explore,rand,u[:,:,j])
    u[0,:,7]=g[0,:,0]
    u[:,:B]=rand[:,:B,None]
    u[:,:,8]=u[:,:,2]
    u[:,:,5]=0
    u[:,:,6]=rand
    check(u,a['act'])
    plus,minus=np.empty_like(b),np.empty_like(b)
    for j,w in enumerate(ix):
        state=np.zeros_like(b[j])
        for t in range(D-1):
            state[t+1],_=physical(w,state[t],gain[j,t]*u[j,t],eps[j,t],eta[j,t])
        check(state[TIMES],a['start'][j])
        for sign,out in [(u[j],a['y'][j]),(1,plus[j]),(-1,minus[j])]:
            _,v=physical(w,state,gain[j,:,None]*sign,eps[j,:,None],eta[j,:,None])
            if isinstance(sign,int):out[:]=v
            else:check(out,v)
    check(plus[:,TIMES],a['plus'])
    check(minus[:,TIMES],a['minus'])
    mid=(plus+minus)/2
    for met,err in dict(cost=(a['y']-goal[:,:,None])**2,
             forecast=(b+u*s-a['y'])**2,effect=(s-(plus-minus)/2)**2,
             both=(s-(plus-minus)/2)**2+(b-mid)**2).items():
        check(err.mean(-1),a[met])


if __name__=='__main__':
    i=int(sys.argv[1])
    d,c=WIDTHS[i//2],CASES[i%2]
    for seed in SEEDS:verify(seed,d,c)
    print(d,c,'all 16 verified')
