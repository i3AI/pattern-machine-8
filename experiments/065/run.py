from pathlib import Path
import sys
import numpy as np
from pm8.probe import Probes,POLICIES as NAMES
from pm8.substitute import Bank
from pm8.requests import decide
BASE=Path(__file__).resolve().parent
SEEDS=range(86500,86516)
CASES=['Drift','Oscillation']
WIDTHS=[6,24]
D,G,H,B=4608,1536,4096,32
K=len(NAMES)
TIMES=[511,1535,1536,2048,4095,4096,4224,4607]

def draws(seed,d):
    r=np.random.default_rng([seed,65,d])
    rot=lambda n:np.linalg.qr(r.normal(size=(n,n)))[0]
    mix,panel=rot(2*d),rot(d)
    init=r.normal(size=(2,d));eps=r.normal(size=(D,2,d))
    event=(r.random(D)<1/32)&(np.arange(D)>=32)
    sensor=r.integers(0,2,D).astype(bool)
    pair=r.random((D,d)).argsort(1)[:,:2]
    angle=r.uniform(np.pi/3,2*np.pi/3,D)*r.choice([-1,1],D)
    nuisance=r.normal(size=(D,d));nx=r.normal(0,.04,(D,2*d))
    ny=r.normal(0,.04,(D,d));sign=r.choice([-1,1],D)
    random=r.integers(d,size=D)
    goal=np.zeros((D,d));goal[G:H]=r.choice([-.7,.7],(H-G,d))
    noise=r.normal(0,.04/np.sqrt(d),size=(D,d,2*d))
    return locals()

def world(seed,d,c):
    a=draws(seed,d)
    mix=a['mix'].copy()
    panel=a['panel']
    state=a['init'].copy()
    if c=='Drift':F=np.eye(2)*.98;rho=.98
    else:
        cs,sn=np.cos(.65),np.sin(.65)
        F=.995*np.array([[cs,-sn],[sn,cs]]);rho=.995
    innovations=np.sqrt(1-rho**2)*a['eps']
    x=a['nuisance']@mix[:,d:].T+a['nx']
    y=a['ny'].copy()
    response=a['noise']
    forks={}
    for t in range(D):
        state=F@state+innovations[t]
        if a['event'][t]:
            i=a['pair'][t]
            u=a['angle'][t]
            R=np.array([[np.cos(u),-np.sin(u)],[np.sin(u),np.cos(u)]])
            moved=state.copy();moved[:,i]=state[:,i]@R.T
            changed=mix.copy();changed[:,i]=mix[:,i]@R
            if G<=t<H:
                # World and Sensor share a passive vector. In Mirror even the pulse agrees with World.
                assert np.max(abs(changed[:,:d]@state[0]-mix[:,:d]@moved[0]))<1e-10
                assert np.max(abs(changed[:,i]@R.T-mix[:,i]))<1e-10
                alt=changed if not a['sensor'][t] else mix
                forks[t]=(np.stack([panel@state[0],panel@moved[0]])+a['ny'][t],
                          alt[:,:d].T*a['sign'][t]+response[t])
            if a['sensor'][t]:mix=changed
            else:state=moved
        response[t]+=mix[:,:d].T*a['sign'][t]
        x[t]+=mix[:,:d]@state[0]
        y[t]+=panel@state[0]
    return dict(x=x,y=y,change=response,forks=forks,**{k:a[k] for k in ['event','sensor','pair','sign','random','goal']})

def action(p,goal):
    u=decide(.8*(goal-p),.64)
    u[...,-1,:]=0
    return u

def simulate(seeds,d,c,hide=False):
    m=len(seeds)
    a=[world(s,d,c) for s in seeds]
    x,y,goal,sign,random=[np.stack([r[k] for r in a]) for k in ['x','y','goal','sign','random']]
    if hide:y[:,G:H]=np.nan
    net=Probes(m,d)
    bank=Bank(m*7,d,d)
    raw=Bank(m,2*d,d)
    picks=np.empty((m,D,7),'i1')
    loss=np.zeros((m,D,K,2))
    pred=np.empty((m,B,K,d))
    examples=[{} for _ in seeds]
    twins=[{} for _ in seeds]
    acts=np.empty((m,D,K,d),'i1')
    for t0 in range(0,D,B):
        j=slice(t0,t0+B)
        z=np.empty((m,B,7,d))
        pairs=[]
        for b in range(B):
            t=t0+b
            pre,f,pick,use=net.choose(t,x[:,t],random[:,t],t>=G)
            picks[:,t]=pick
            change=np.stack([r['change'][t] for r in a])
            code=net.sense(x[:,t],change,sign[:,t],use)
            z[:,b]=code
            for i,r in enumerate(a):
                if t in TIMES or t in r['forks']:
                    examples[i][t]=[pre[i],f[i],code[i]]
                if t in r['forks']:
                    target,other=r['forks'][t]
                    alternative=np.where(use[i],(other*sign[i,t])@x[i,t],pre[i])
                    pairs.append((b,i,t,target,alternative))
        inp=z.swapaxes(1,2).reshape(m*7,B,d)
        pred[:,:,:7]=bank(inp).reshape(m,7,B,d).swapaxes(1,2)
        pred[:,:,7]=raw(x[:,j]);pred[:,:,8]=0
        cmd=action(pred,goal[:,j,None])
        acts[:,j]=cmd
        loss[:,j,:,0]=((pred-y[:,j,None])**2).mean(-1)
        panel=y[:,j,None]+.8*cmd
        loss[:,j,:,1]=((panel-goal[:,j,None])**2).mean(-1)
        for i,r in enumerate(a):
            for t in TIMES:
                if t0<=t<t0+B:examples[i][t].append(pred[i,t-t0].copy())
        for b,i,t,target,other in pairs:
            w=bank.w.reshape(m,7,d+1,d)[i]
            fact=pred[i,b].copy()
            alt=fact.copy()
            alt[:7]=np.einsum('ij,ijk->ik',other,w[:,1:])+w[:,0]
            examples[i][t].append(fact)
            branches=np.stack((fact,alt) if a[i]['sensor'][t] else (alt,fact))
            twins[i][t]=(target,branches,action(branches,goal[i,t]))
        net.learn()
        if t0<G or t0>=H:
            taught=panel-.8*cmd
            bank.observe(inp,taught[:,:,:7].swapaxes(1,2).reshape(m*7,B,d))
            raw.observe(x[:,j],taught[:,:,7])
    for i,r in enumerate(a):
        et=sorted(examples[i])
        ft=sorted(twins[i])
        yield dict(seed=seeds[i],d=d,c=c,pick=picks[i],cmd=acts[i],loss=loss[i],y=y[i],goal=goal[i],event=r['event'],
                   sensor=r['sensor'],pair=r['pair'],times=et,x=x[i,et],fork=ft,
                   **{k:np.stack([examples[i][t][b] for t in et]) for b,k in enumerate(['pre','prior','code','pred'])},
                   **{k:np.stack([twins[i][t][b] for t in ft]) for b,k in enumerate(['target','branches','act'])})
def name(s,d,c):return BASE/'runs'/f'{s}-{c}-{d}.npz'
def load(s,d,c):
    with np.load(name(s,d,c)) as r:return dict(r)
def jobs(i):return WIDTHS[i//2],CASES[i%2]
def batch(d,c,hide=False):
    for j in range(0,16,4):
        yield from simulate(SEEDS[j:j+4],d,c,hide)
if __name__=='__main__':
    d,c=jobs(int(sys.argv[1]))
    for r in batch(d,c):
        np.savez_compressed(name(r['seed'],d,c),**r)
    print(c,d,'saved')
