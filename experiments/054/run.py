from pathlib import Path
import numpy as np
from pm8.requests import Population,sparse,dense
from pm8.evidence import Ridge
from pm8.referral import skip
from pm8.multirate import population,correct

BASE=Path(__file__).resolve().parent
CASES=['Store','Queue']
SIZES=[4,16]
SEEDS=range(85400,85420)
METHODS=['Combine','One','Rotate','Idle','Random','Dense','Actual']
D=4096
J=3072
R=3584


def rng(s,c,n,k):return np.random.default_rng([s,54,CASES.index(c),n,k])


def draw(s,c,n,k):
    r=rng(s,c,n,k)
    m=2*n
    a=skip(r.integers(m-1,size=m),np.arange(m)[:,None])
    b=skip(r.integers(m-2,size=m),np.column_stack([np.arange(m),a]))
    return np.column_stack([a,b]),r.integers(m-3,size=(m,D*(8 if k==2 else 1)//64))


def config(s,c,n):
    r=rng(s,c,n,0)
    a=r.permutation(n)
    w=np.zeros((n,n))
    w[np.arange(n),a]=r.choice([-1,1],n)
    w[np.arange(n),np.roll(a,1)]=.75*r.choice([-1,1],n)
    goal=r.choice([-1,1],(D,n)).astype('i1')
    mask=np.arange(n)==r.integers(n,size=(D,1))
    mask[J:R]=True
    explore=r.random(D)<.25
    explore[[J,R]]=False
    random=r.choice([-1,1],(D,n)).astype('i1')
    # The first mask in each branch set always reproduces the factual goal.
    codes=r.choice(2**n-1,15 if n==4 else 127,replace=False)+1
    probes=goal[J]*(1-2*((np.r_[0,codes][:,None]>>np.arange(n))&1))
    return dict(W=w,goal=goal,mask=mask,explore=explore,random=random,probes=probes.astype('i1'))


def noise(s,c,n):
    r=rng(s,c,n,3)
    return r.normal(0,.13,(D,8,n)) if c=='Store' else r.random((D,8,n))


def evolve(c,start,w,eps,action):
    # batch, alternative, level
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


def evaluate(c,state,w,eps,base,slots,slopes,db,dj,g,mask,rand,explore):
    n=g.shape[1]
    together,one=sparse(base,slots,slopes,g,mask)
    actions=np.stack([together,one,np.roll(together,1,axis=1),0*one,rand,
                      dense(db,dj,g,mask),np.where(explore[:,None],rand,together)],1)
    read=actions[np.arange(len(g))[:,None,None,None],np.arange(len(METHODS))[None,:,None,None],
                 slots[:,None].clip(min=0)]
    pred=base[:,None]+(read*slopes[:,None]).sum(3)
    pred[:,5]=db+np.einsum('bij,bj->bi',dj,actions[:,5])
    path=evolve(c,state,w,eps,actions)
    return dict(act=actions,pred=pred.astype('f4'),mean=path.mean(2).astype('f4')),path[:,-1]


def run(seeds,c,n):
    m=len(seeds)
    cfg=[config(s,c,n) for s in seeds]
    def col(k):return np.stack([a[k] for a in cfg])
    w,goal,mask,rand,explore=map(col,['W','goal','mask','random','explore'])
    errors=np.stack([noise(s,c,n) for s in seeds])
    first,ranks=[np.concatenate([u[:n] for u in v]) for v in zip(*(draw(s,c,n,1) for s in seeds))]
    net=Population(first,ranks,n)
    direct=Ridge(m*n,n+5)
    h=np.zeros((m,2*n,4))
    history=np.zeros((m,2*n,32,4))
    y=np.zeros((m,n,32))
    state=np.zeros((m,n))
    data={}
    def save(k,v):data.setdefault(k,[]).append(v.copy())
    forks={}
    for t in range(D):
        b,i=divmod(t,32)
        if i==0:
            net.begin(b)
            slots=net.slots.reshape(m,n,3)
            slope=net.slope.reshape(m,n,3)
            dw=direct.issue().reshape(m,n,-1)
            save('link',(slots+n).astype('u1'))
            save('slope',slope)
            save('direct',dw)
        db=dw[:,:,0]+(h[:,:n]*dw[:,:,1:5]).sum(2)
        context=(state,w,errors[:,t],net.idle(h),slots,slope,db,dw[:,:,5:])
        if t in [J,R]:
            single=np.tile(np.eye(n,dtype=bool),(m,2,1))
            goals=np.broadcast_to(np.repeat([1,-1],n)[None,:,None],single.shape).astype('i1')
            sets=[('before' if t==J else 'after',goals,single)]
            if t==J:sets.append(('joint',col('probes'),np.ones_like(col('probes'),bool)))
            for label,gs,ms in sets:
                k=gs.shape[1]
                repeat=lambda x:np.repeat(x,k,axis=0)
                alt,_=evaluate(c,*map(repeat,context),gs.reshape(-1,n)*.7,ms.reshape(-1,n),
                               repeat(rand[:,t]),np.zeros(m*k,bool))
                for key,v in alt.items():forks[label+'_'+key]=v.reshape(m,k,len(METHODS),n)
        out,path=evaluate(c,*context,goal[:,t]*.7,mask[:,t],rand[:,t],explore[:,t])
        for k,v in out.items():save(k,v)
        h[:,n:,-1]=out['act'][:,-1]
        history[:,:,i]=h
        y[:,:,i]=path.mean(1)
        state=path[:,-1]
        if i==31:
            target=y.reshape(m*n,32)
            net.learn(b,history,target)
            commands=history[:,n:,:,-1].swapaxes(1,2)
            x=np.concatenate([np.ones((m,n,32,1)),history[:,:n],
                              np.broadcast_to(commands[:,None],(m,n,32,n))],3)
            direct.observe(x.reshape(m*n,32,-1),target)
        h=np.roll(h,-1,axis=2)
        h[:,:n,-1]=y[:,:,i]
        h[:,n:,-1]=0
    arrays={k:np.stack(v,1) for k,v in data.items()}
    for j,s in enumerate(seeds):
        yield dict(seed=s,**cfg[j],**{k:v[j] for k,v in {**arrays,**forks}.items()})


def name(s,c,n):return BASE/'runs'/f'{s}-{c}-{n}.npz'


def load(s,c,n):
    with np.load(name(s,c,n)) as z:return dict(z)


if __name__=='__main__':
    import sys
    c,n=CASES[int(sys.argv[1])//2],SIZES[int(sys.argv[1])%2]
    for a in run(SEEDS,c,n):
        np.savez_compressed(name(a['seed'],c,n),**a)
    print(c,n,'completed')
