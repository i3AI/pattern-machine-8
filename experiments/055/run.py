import sys
from pathlib import Path
import numpy as np
from pm8.evidence import Ridge
from pm8.referral import skip
from pm8.requests import Population,decide
from pm8.route import Contacts,Route
from pm8.multirate import population,correct

BASE=Path(__file__).resolve().parent
CASES=['Store','Queue']
REGIMES=['Stable','Changed']
SEEDS=range(85500,85520)
N=8
D=5120
G=2048
J=4096
R=4352
L=4864
METHODS=['Open','Relay','Wrong','Old','Direct','Factored','Idle','Random','Actual']
LOCAL=['Local','Idle','Random','Dense']
TIMES=[G-1,J-1,J,R-1,R,L-1,L]
SIGNS=(1-2*((np.arange(256)[:,None]>>np.arange(N))&1))*.7


def rng(s,c,i):return np.random.default_rng([s,55,CASES.index(c),i])


def draw(s,c,n,k):
    r=rng(s,c,k)
    m=3*n if k==4 else 2*n
    a=skip(r.integers(m-1,size=m),np.arange(m)[:,None])
    b=skip(r.integers(m-2,size=m),np.column_stack([np.arange(m),a]))
    return np.column_stack([a,b]),r.integers(m-3,size=(m,D*(8 if k==2 else 1)//64))


def config(s,c,regime):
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
    rand=r.choice([-1,1],(D,N)).astype('i1')
    explore=r.random(D)<.25
    explore[[0,G,J,R,L]]=False
    return dict(W=w,V=new if regime=='Changed' else w,H=h,goal=goal,random=rand,explore=explore)


def noise(s,c):
    r=rng(s,c,3)
    return r.normal(0,.13,(D,8,N)) if c=='Store' else r.random((D,8,N))


def upper_noise(s,c):return rng(s,c,6).normal(0,.05,(D,N))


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


def affine(w,h):
    return w[:,:,0]+(h*w[:,:,1:5]).sum(2)


def mv(a,b):return np.einsum('bij,bj->bi',a,b)


def action(b,j,goal,h=None):
    return decide(np.einsum('bi,bij->bj',goal-b,j),(j**2 if h is None else h).sum(1))


def learn(fit,h,target,*extra):
    m=len(h)
    x=[np.ones((m,N,32,1)),h[:,:N]]
    for v in extra:x.append(np.broadcast_to(v[:,None],(m,N,32,N)))
    fit.observe(np.concatenate(x,3).reshape(m*N,32,-1),target)


def run(seeds,c,regime,hide_test=False):
    m=len(seeds)
    cfg=[config(s,c,regime) for s in seeds]
    def col(k):return np.stack([a[k] for a in cfg])
    w,v,h,goal,rand,explore=map(col,['W','V','H','goal','random','explore'])
    eps=np.stack([noise(s,c) for s in seeds])
    eta=np.stack([upper_noise(s,c) for s in seeds])
    if hide_test:eta[:,G:R]+=100
    def unit(k):
        first,ranks=[np.concatenate([u[:N] for u in vs]) for vs in zip(*(draw(s,c,N,k) for s in seeds))]
        return Population(first,ranks,N)
    low,top,only=map(unit,[1,4,5])
    df,du,dd=[Ridge(m*N,d) for d in (5+N,5+N,5+2*N)]
    a=np.zeros((m,2*N,4))
    z=np.zeros((m,3*N,4))
    ah=np.zeros((m,2*N,32,4))
    zh=np.zeros((m,3*N,32,4))
    ys=np.zeros((m,N,32))
    zs=np.zeros_like(ys)
    state=np.zeros((m,N))
    data={}
    def save(key,x):data.setdefault(key,[]).append(x.copy())
    def weights(net):return net.issue().reshape(m,N,-1)
    for t in range(D):
        visible=t<G or t>=R
        b,i=divmod(t,32)
        ub=(t if t<G else max(G,t-(R-G)))//32
        if i==0:
            low.begin(b)
            lo=Contacts(low)
            dw=weights(df)
            if t==G:
                from copy import deepcopy
                frozen=deepcopy(low)
                old=Contacts(frozen)
            if t<=G or t>R:
                top.begin(ub)
                only.begin(ub)
                up,wrong,via=Contacts(top),Contacts(top,True),Contacts(only)
                uw,rw=weights(du),weights(dd)
            for key,net in zip(['lower','open','relay'],[low,top,only]):
                save(key,net.net.peers.reshape(m,N,3).astype('u1'))
                save(key+'J',net.slope.reshape(m,N,3))
            for key,d in zip(['dense','factor','direct'],[dw,uw,rw]):save(key,d)
        # Prior histories at both stages have a zero placeholder for current input.
        base=low.idle(a)
        upper=top.idle(z)
        b0=base if t<G else frozen.idle(a)
        zr=z.copy()
        zr[:,N:2*N]=np.roll(zr[:,N:2*N],-1,axis=1)
        routes=[Route(lo,up,base,upper),Route(lo,via,base,only.idle(z[:,:2*N])),
                Route(lo,wrong,base,top.idle(zr)),Route(lo if t<G else old,up,b0,upper)]
        db=affine(dw,a[:,:N])
        dj=dw[:,:,5:]
        direct=affine(rw,z[:,:N])+mv(rw[:,:,5:5+N],a[:,:N,-1])
        dr=rw[:,:,5+N:]
        ub0=affine(uw,z[:,:N])+mv(uw[:,:,5:],db)
        uj=uw[:,:,5:]@dj
        uh=(uw[:,:,5:]**2)@(dj**2)
        g=.7*goal[:,t]
        random=rand[:,t]
        actions=[r.command(g) for r in routes]+[action(direct,dr,g),action(ub0,uj,g,uh),0*random,random]
        loc=[lo.command(base,g),0*random,random,action(db,dj,g)]
        cmd=np.where(explore[:,t,None],random,actions[0] if J<=t<L else loc[0])
        actions.append(cmd)
        def predictions(u):
            return [r.predict(u[k]) for k,r in enumerate(routes)]+[direct+mv(dr,u[4]),ub0+mv(uj,u[5])]+[routes[0].predict(q) for q in u[6:]]
        act=np.stack(actions,1)
        local=np.stack(loc,1)
        save('act',act)
        save('local',local)
        save('pred',np.stack(predictions(actions),1).astype('f4'))
        save('factual',np.stack(predictions([cmd]*6),1).astype('f4'))
        save('levelPred',np.stack([base+lo.forward(q) for q in loc[:3]]+[db+mv(dj,loc[3])],1).astype('f4'))
        save('chosen',base+lo.forward(cmd))
        current=w if t<G else v
        path=evolve(c,state,current,eps[:,t],np.concatenate([act,local],1))
        mean=path.mean(2)
        out=mean[:,:9]@h.transpose(0,2,1)+eta[:,t,None]
        save('out',out.astype('f4'))
        save('level',mean[:,9:].astype('f4'))
        if t in TIMES:save('states',state)
        if t in [J,L]:
            # Dense arrays here are only a vectorized evaluation of the immutable probes.
            def mat(edges):
                M=np.zeros((m,N,2*N))
                # Several past inputs have zero slope. Accumulate explicitly for slot zero.
                np.add.at(M,(edges.rows,np.arange(N)[None,:,None],edges.idx),edges.j)
                return M
            def variants(b0,j0,h0):
                votes=(SIGNS[None]-b0[:,None])@j0
                return decide(votes,h0.sum(1)[:,None])
            def probe(r):
                lm=mat(r.low)[:,:,:N]
                um=mat(r.upper)
                return variants(r.idle,um[:,:,:N]@lm+um[:,:,N:],(um[:,:,:N]**2)@(lm**2)+um[:,:,N:]**2)
            lm=mat(lo)[:,:,:N]
            replicate=lambda x:np.broadcast_to(x[:,None],(m,256,N))
            local_probes=[variants(base,lm,lm**2),replicate(0*random),replicate(random),variants(db,dj,dj**2)]
            all_probes=[*map(probe,routes),variants(direct,dr,dr**2),variants(ub0,uj,uh),replicate(0*random),replicate(random)] if t==J else []
            if t==J:all_probes.append(all_probes[0])
            probes=np.stack(all_probes+local_probes,2)
            branch=evolve(c,state,current,eps[:,t],probes.reshape(m,-1,N)).mean(2).reshape(probes.shape)
            if t==J:
                save('jointAct',probes[:,:,:9])
                save('jointOut',(np.einsum('bqmi,bji->bqmj',branch[:,:,:9],h)+eta[:,t,None,None]).astype('f4'))
            save('soloAct',probes[:,:,-4:])
            save('soloOut',branch[:,:,-4:].astype('f4'))
        level=mean[:,8]
        state=path[:,8,-1]
        target=out[:,8] if visible else np.zeros_like(level)
        a[:,N:,-1]=cmd
        z[:,N:2*N,-1]=level
        z[:,2*N:,-1]=cmd
        ah[:,:,i]=a
        zh[:,:,i]=z
        ys[:,:,i]=level
        zs[:,:,i]=target
        if i==31:
            y=ys.reshape(m*N,32)
            low.learn(b,ah,y)
            motors=ah[:,N:,:,-1].swapaxes(1,2)
            learn(df,ah,y,motors)
            if visible:
                y=zs.reshape(m*N,32)
                top.learn(ub,zh,y)
                only.learn(ub,zh[:,:2*N],y)
                learn(du,zh,y,ys.swapaxes(1,2))
                learn(dd,zh,y,ah[:,:N,:,-1].swapaxes(1,2),motors)
        a=np.roll(a,-1,axis=2)
        a[:,:N,-1]=level
        a[:,N:,-1]=0
        z=np.roll(z,-1,axis=2)
        z[:,:N,-1]=target
        z[:,N:,-1]=0
    arrays={k:np.stack(v,1) for k,v in data.items()}
    for j,s in enumerate(seeds):
        yield dict(seed=s,**cfg[j],**{k:v[j] for k,v in arrays.items()})


def name(s,c,r):return BASE/'runs'/f'{s}-{c}-{r}.npz'


def load(s,c,r):
    with np.load(name(s,c,r)) as z:return dict(z)


if __name__=='__main__':
    k=int(sys.argv[1])
    c,r=CASES[k//2],REGIMES[k%2]
    for a in run(SEEDS,c,r):np.savez_compressed(name(a['seed'],c,r),**a)
    print(c,r,'complete')
