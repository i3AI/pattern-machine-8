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


def verify(seed,N,c):
    a=load(seed,N,c)
    x,mask,gain,goal,cmd,eta,noise,contacts,proj,true,foil,draw,w=inputs(seed,N,c)
    check(a['contacts'],contacts)
    check(a['goal'],goal[-1])
    check([true,foil,draw],[a['true'],a['foil'],a['draw']])
    assert true!=foil
    check(np.sort(contacts.reshape(-1,N),axis=1),np.tile(np.arange(N),((H-G)//N,1)))
    check(mask.sum(-1),6)
    check(a['raw'],x[:,TIMES]);check(a['past'],x[:,np.array(TIMES)-1])
    check(a['mask'],mask[:,TIMES]);check(a['projection'],proj)
    u=a['teachers']
    _,out=trajectory(w,u.swapaxes(0,1),gain[:-1].swapaxes(0,1),noise[0],eta[:-1].swapaxes(0,1))
    y=out.swapaxes(0,1)
    previous=np.zeros_like(y)
    previous[:,1:]=y[:,:-1]
    early=np.empty_like(y)
    z=np.zeros((N+1,D+1,6))
    level,enc,temporal,back,revise=[AuditBank(N+1,p,q) for p,q in [(6,6),(18,6),(6,6),(6,18),(18,6)]]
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
    check(a['previous'],early[:,np.array(TIMES)-1])
    # Reproduce all links individually from exactly the permitted observations.
    bank=[]
    scores=[]
    for k in range(N):
        raw=np.column_stack([x[k+1,G-1:-1],np.where(mask[k+1,G:],x[k+1,G:],0)])
        visits=np.flatnonzero(contacts==k)
        fit_scores=[]
        mapped=[]
        for f in [early[k+1,G:],raw,raw@proj]:
            link=AuditFit(f.shape[-1],6)
            errors=[]
            for ids in visits.reshape(-1,16):
                target=z[0,G+ids+1]
                errors.extend(((target-link(f[ids]))**2).mean(1))
                link.update(f[ids],target)
            fit_scores.append(np.mean(errors[16:]))
            mapped.append(link(f[H-G-1:]))
        bank.append(mapped)
        scores.append(fit_scores)
    check(a['loss'],np.array(scores).T)
    k,l,o=np.argmin(scores,axis=0)
    check(a['pick'],[k,l,o])
    check(a['source'],[k,true,draw,k,k,-1,-1,-1,l,o])
    zero=np.zeros((D-H,6))
    msgs=np.stack([bank[k][0][1:],bank[true][0][1:],bank[draw][0][1:],bank[k][0][:-1],
                   early[k+1,H:],zero,zero,early[0,H:],bank[l][1][1:],bank[o][2][1:]],axis=1)
    check(msgs[np.array(TIMES)-H],a['msg'])
    state,y=trajectory(1-w,a['action'],gain[-1,:,None],noise[1],eta[-1,:,None])
    check(y,a['y'])
    check(a['state'],state[TIMES])
    u=a['action']
    prior=np.zeros_like(y)
    prior[1:G+1]=y[:G]
    y_hidden=y.copy()
    y_hidden[G:]=np.nan
    b,s=np.empty_like(y),np.empty_like(y)
    level,reader=AuditFit(6,6),AuditFit(6,6)
    for t in range(0,D,B):
        j=slice(t,t+B)
        b[j]=level(prior[j])
        s[j]=reader(early[0,j])[:,None] if t<H else reader(msgs[t-H:t-H+B])
        g=choose(s[j],b[j],goal[-1,j,None])
        if t==0:g[:]=cmd[-1,:,None]
        if t>=H:g[:,6]=0
        check(g,u[j])
        if t<G:
            teacher=z[0,t+1:t+B+1]
            q=reader(teacher)
            v=u[j,0]
            obs=y_hidden[j,0]
            level.update(prior[j,0],obs-v*q)
            reader.update(teacher,np.where(v==0,q,v*(obs-b[j,0])))
    check(b[TIMES],a['base']);check(s[TIMES],a['slope'])
    plus,minus=[physical(1-w,state,gain[-1,:,None]*i,noise[1].swapaxes(1,2),eta[-1,:,None])[1] for i in [1,-1]]
    check(plus[TIMES],a['plus']);check(minus[TIMES],a['minus'])
    check(a['cost'],np.mean((y-goal[-1,:,None])**2,-1))
    err=(s-(plus-minus)/2)**2
    check(a['effect'],err.mean(-1))
    check(a['both'],(err+(b-(plus+minus)/2)**2).mean(-1))


if __name__=='__main__':
    i=int(sys.argv[1]);N,c=WIDTHS[i//2],CASES[i%2]
    for seed in SEEDS:verify(seed,N,c)
    print(c,N,'all verified')
