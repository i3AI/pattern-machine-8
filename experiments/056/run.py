import sys
from pathlib import Path
import numpy as np
from pm8.succession import initial,prepare
from pm8.evidence import Ridge
from pm8.requests import decide
from pm8.referral import skip
from pm8.multirate import population,correct

BASE=Path(__file__).resolve().parent
CASES=['Store','Queue']
REGIMES=['Same','Cross']
SEEDS=range(85600,85620)
N=6
P=24
D=4096
G=1536
J=3328
R=3584
TIMES=[G-1,G,2048,2304,2560,3072,J,R-1,R,D-1]
METHODS=['Bridge','Copy','RandomCode','Broken','Raw','Clean','Direct','Idle','Random','Actual']
SIGNS=(1-2*((np.arange(64)[:,None]>>np.arange(N))&1))*.7


def bank(t):return min(4,max(0,(t-G)//512+1))
def rng(s,c,k):return np.random.default_rng([s,56,CASES.index(c),k])


def config(s,c):
    r=rng(s,c,0)
    def wiring(x,y):
        w=np.zeros((N,N))
        a=r.permutation(N)
        for i,q in enumerate([x,y]):w[np.arange(N),np.roll(a,i)]=q*r.choice([-1,1],N)
        return w
    w=wiring(1,.75)
    new=wiring(1,.75)
    h=wiring(.65,.45)
    goal=r.choice([-1,1],(D,N)).astype('i1')
    random=r.choice([-1,1],(D,N)).astype('i1')
    explore=r.random(D)<.25
    explore[::512]=False
    views=r.normal(size=(6,P,N))/np.sqrt(N)
    basis=np.linalg.qr(r.normal(size=(6,P,N)))[0]
    return dict(W=w,V=new,H=h,goal=goal,random=random,explore=explore,views=views,basis=basis)


def noise(s,c,regime):
    a=rng(s,c,1).normal(0,.13,(D,8,N))
    b=rng(s,c,2).random((D,8,N))
    eps,other=(a,b) if c=='Store' else (b,a)
    if regime=='Cross':eps[G:]=other[G:]
    return eps,rng(s,c,3).normal(0,.05,(D,N))


def sensor_noise(s,c):
    # Draws indexed by older/newer role. Each observation is independent in time.
    return rng(s,c,4).normal(0,.45,(D,2,1,P))+rng(s,c,5).normal(0,.16,(D,2,8,P))


def process(c,r,t):return c if t<G or r=='Same' else CASES[1-CASES.index(c)]


def evolve(c,start,w,eps,action):
    u=action@w.transpose(0,2,1)
    v=start[:,None,:]
    path=[]
    for t in range(8):
        z=eps[:,t,None]
        cmd=0 if t<3 else u
        if c=='Store':v=.84*v+.19*cmd+z
        else:
            q=np.rint(v*6+6)
            q=q+np.where(z<.5-.045*(q-6)+.22*cmd,1,-1)
            v=(q.clip(0,12)-6)/6
        path.append(np.broadcast_to(v,u.shape))
    return np.stack(path,2)


class Layer:
    def __init__(self,m,n,d):
        self.m,self.n,self.d=m,n,d
        self.reg=Ridge(m*n,5+d)
        self.history=np.zeros((m,n,4))
        self.batch=np.zeros((m,n,32,5+d))
        self.y=np.zeros((m,n,32))

    def begin(self):
        self.w=self.reg.issue().reshape(self.m,self.n,-1)
        self.j=self.w[:,:,5:]

    def base(self):
        return self.w[:,:,0]+(self.history*self.w[:,:,1:5]).sum(2)

    def record(self,i,x,y,visible=True):
        if visible:
            self.batch[:,:,i,0]=1
            self.batch[:,:,i,1:5]=self.history
            self.batch[:,:,i,5:]=x[:,None,:]
            self.y[:,:,i]=y
            if i==31:self.reg.observe(self.batch.reshape(-1,32,5+self.d),self.y.reshape(-1,32))
        self.history[:,:,:3]=self.history[:,:,1:]
        self.history[:,:,3]=y if visible else 0


def run(seeds,c,r,perturb=False):
    m=len(seeds)
    cfg=[config(s,c) for s in seeds]
    def col(k):return np.stack([a[k] for a in cfg])
    w,v,h,goal,rand,explore,views,basis=map(col,['W','V','H','goal','random','explore','views','basis'])
    eps,eta=map(np.stack,zip(*(noise(s,c,r) for s in seeds)))
    if perturb:eta[:,G:R]+=100
    offsets=np.stack([sensor_noise(s,c).mean(2) for s in seeds])
    maps=np.stack([initial(b[:2]) for b in basis])
    raw=np.empty((m,2,256,P))
    last=np.zeros((m,P))
    state=np.zeros((m,N))
    # First four compact representations and the clean reference share vectorized code.
    lower=Layer(m*5,N,N)
    upper=Layer(m*5,N,N)
    full=Layer(m,P,N)
    reader=Layer(m,N,P)
    direct=Layer(m,N,P+N)
    layers=[lower,upper,full,reader,direct]
    data={}
    def save(k,val):data.setdefault(k,[]).append(val.copy())
    def flatten(x):return np.repeat(x,5,axis=0)
    def apply(j,z):return np.einsum('bij,bj->bi',j,z)
    def stack(x,y):return np.concatenate([x.reshape(m,5,N)[:,:4],y[:,None],x.reshape(m,5,N)[:,4:]],1)
    for t in range(D):
        k=bank(t)
        i=t%32
        if t==G:state.fill(0)
        if t%256==0:save('maps',maps)
        if i==0:
            for net in layers:net.begin()
            def pair(a,b):return b.j@a.j,((b.j**2)@(a.j**2)).sum(1)
            j,p=pair(lower,upper)
            fullj,fullp=pair(full,reader)
            mat=np.concatenate([j.reshape(m,5,N,N)[:,:4],fullj[:,None],j.reshape(m,5,N,N)[:,4:],
                                direct.j[:,None,:,P:]],1)
            pen=np.concatenate([stack(p,fullp),np.square(direct.j[:,:,P:]).sum(1)[:,None]],1)
        b=lower.base()
        base=upper.base()+apply(upper.j,b)
        fb=reader.base()+apply(reader.j,full.base())
        db=direct.base()+apply(direct.j[:,:,:P],last)
        base=np.concatenate([stack(base,fb),db[:,None]],1)
        votes=np.einsum('bkij,bki->bkj',mat,goal[:,t,None]*.7-base)
        controls=decide(votes,pen)
        cmd=np.where(explore[:,t,None],rand[:,t],controls[:,0])
        actions=np.concatenate([controls,np.zeros_like(cmd[:,None]),rand[:,t,None],cmd[:,None]],1)
        ids=[0,1,2,3,4,5,6,0,0,0]
        save('act',actions)
        save('pred',(base[:,ids]+np.einsum('bkij,bkj->bki',mat[:,ids],actions)).astype('f4'))
        save('chosen',(b+apply(lower.j,flatten(cmd))).reshape(m,5,N)[:,0])
        current=w if t<G else v
        world=process(c,r,t)
        if t in TIMES:save('states',state)
        if t==J:
            votes=np.einsum('bkij,bqki->bqkj',mat,SIGNS[None,:,None]-base[:,None])
            controls=decide(votes,pen[:,None])
            random=np.broadcast_to(rand[:,t,None,None],(m,64,1,N))
            probes=np.concatenate([controls,0*random,random,controls[:,:,:1]],2)
            alt=evolve(world,state,current,eps[:,t],probes.reshape(m,-1,N)).mean(2).reshape(m,64,10,N)
            save('probeAct',probes)
            save('probeOut',(np.einsum('bqmi,bji->bqmj',alt,h)+eta[:,t,None,None]).astype('f4'))
        path=evolve(world,state,current,eps[:,t],actions)
        means=path.mean(2)
        out=means@h.transpose(0,2,1)+eta[:,t,None]
        save('out',out.astype('f4'))
        state=path[:,-1,-1]
        z=means[:,-1]
        observed=np.einsum('bapn,bn->bap',views[:,k:k+2],z)+offsets[:,t]
        raw[:,:,t%256]=observed
        x=observed[:,0]
        msg=np.einsum('bipj,bp->bij',maps[:,:,0,:-1],x)+maps[:,:,0,-1]
        broken=np.roll(msg[:,0],k,1)
        codes=np.concatenate([msg,broken[:,None],z[:,None]],1).reshape(m*5,N)
        save('code',msg.astype('f4'))
        visible=t<G or t>=R
        target=out[:,-1] if visible else np.zeros_like(z)
        lower.record(i,flatten(cmd),codes)
        upper.record(i,codes,flatten(target),visible)
        full.record(i,cmd,x)
        reader.record(i,x,target,visible)
        direct.record(i,np.column_stack([last,cmd]),target,visible)
        last=x
        if t%256==255 and t+1<D:
            maps=np.stack([prepare(xx[0],xx[1],bb[k:k+3],mm,k==0,bank(t+1)!=k)
                           for xx,bb,mm in zip(raw,basis,maps)])
    result={k:np.stack(v,1) for k,v in data.items()}
    for j,s in enumerate(seeds):
        yield dict(seed=s,**cfg[j],**{k:v[j] for k,v in result.items()})


def name(s,c,r):return BASE/'runs'/f'{s}-{c}-{r}.npz'
def load(s,c,r):
    with np.load(name(s,c,r)) as z:return dict(z)


if __name__=='__main__':
    i=int(sys.argv[1])
    c,r=CASES[i//2],REGIMES[i%2]
    for a in run(SEEDS,c,r):np.savez_compressed(name(a['seed'],c,r),**a)
    print(c,r,'complete')
