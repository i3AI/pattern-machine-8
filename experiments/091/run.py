from pathlib import Path
import numpy as np,sys,importlib,json,time
from pm8.reference import Sensory,Reference,Bank
from pm8.substitute import Teachers
from pm8.requests import decide
from pm8.glimpse import digest
prior=importlib.import_module('experiments.062.run')
D,B,G=4096,32,1536
CHANGES=prior.CHANGES;CASES=prior.CASES
BASE=Path(__file__).resolve().parent
NAMES=[rep+method for method in ['','Template','Ridge','Fixed'] for rep in ['Effect','Sense','Next']]+['Idle','Mirror']
K=len(NAMES)
SEEDS=np.arange(89100,89116)
def job(i):
    return SEEDS[(i%4)*4:(i%4+1)*4],(3,12)[i//16],CASES[i//8%2],i//4%2
def path(i):return BASE/'runs'/f'{i:02d}.npz'
def read(i):
    with np.load(path(i)) as f:return dict(f)
def inputs(seed,N,c,together):
    rng=np.random.default_rng([seed,62,N])
    w=CASES.index(c)
    change=np.repeat(CHANGES,N//3)[rng.permutation(N)]
    if together:change[:]=2816
    order=rng.permutation(3)
    polarity=rng.choice([-1,1],3)
    e=np.empty((D,3),'i1')
    e[0]=rng.choice([-1,1],3)
    flip=np.where(rng.random(e.shape)<.12,-1,1)
    for t in range(1,D):e[t]=e[t-1,order]*polarity*flip[t]
    latent=np.concatenate((np.broadcast_to(e,(N,D,3)),rng.normal(size=(N,D,6))),axis=2)
    mix=rng.normal(size=(2,N,9,18))/np.sqrt(3)
    x=latent@mix[0]
    axes=np.empty((2,N+1,6,3))
    for z in range(2):
        for i in range(N+1):
            for j in (0,3):
                v=rng.permutation(3)
                axes[z,i,j:j+3]=.75*np.eye(3)[v]*rng.choice([-1,1],(3,1))+.25*np.eye(3)[np.roll(v,1)]*rng.choice([-1,1],(3,1))
    gain=1.5*e@axes[0].transpose(0,2,1)
    for i,t in enumerate(change):
        x[i,t:]=latent[i,t:]@mix[1,i]
        gain[i,t:]=1.5*e[t:]@axes[1,i].T
    x+=rng.normal(0,.15,x.shape)
    mask=rng.random(x.shape).argsort(2)<6
    goal=rng.choice([-.7,.7],(N+1,1,6))*np.where(rng.random(gain.shape)<.9,1,-1)
    goal[-1,:G]=rng.choice([-.7,.7],(G,1))
    goal[-1,G:]=np.where(rng.integers(1,63,(D-G,1))&(1<<np.arange(6)),.7,-.7)
    cmd=rng.choice([-1,1],(N+1,B,6)).astype('i1')
    eta=rng.normal(0,.05,gain.shape)
    noise=[]
    for j,k in [(w,N),(1-w,1)]:
        shp=(D,8,k,6)
        noise.append(rng.random(shp) if j else rng.normal(0,.13,shp))
    return x,mask,gain,goal,cmd,eta,noise,change,axes,w
def world(i):
    seeds,n,c,together=job(i)
    a=[inputs(seed,n,c,together) for seed in seeds]
    s=len(a)
    x,mask,gain,goal,cmd,eta=[np.stack(t) for t in list(zip(*a))[:6]]
    noise=[np.stack([row[6][k] for row in a],axis=2) for k in range(2)]
    proj=np.stack([np.linalg.qr(np.random.default_rng([91,seed,n]).normal(size=(n,18,6)))[0] for seed in seeds])
    return x,mask,gain,goal,cmd,eta,noise,np.stack([row[7] for row in a]),proj,CASES.index(c)
def population(env):
    x,mask,gain,goal,cmd,eta,noise,change,proj,w=env
    s,n=x.shape[:2];sn=s*n
    teachers=Teachers(sn,18,6)
    sensory=[Sensory(sn,proj.reshape(sn,18,6),flag) for flag in (False,True)]
    ref=Reference(s,n)
    v=np.zeros((s,n,6));last=v.copy()
    act=np.empty((s,n,D,6),'i1');src_cost=np.empty((s,n,D))
    msg,full=[np.empty((s,D,K,6)) for _ in range(2)]
    power,spread=[np.empty((s,D,12)) for _ in range(2)]
    maps=[];traces=[]
    for t in range(0,D,B):
        sl=slice(t,t+B)
        xs=x[:,:,sl].reshape(sn,B,18);ms=mask[:,:,sl].reshape(sn,B,18)
        data=[model.issue(xs,ms) for model in [teachers]+sensory]
        m,z=[np.stack(vs,1).reshape(s,n,3,B,6).swapaxes(1,2) for vs in zip(*data)]
        spoken=ref.send(z)
        for out,a in [(msg,ref.send(m)),(full,spoken)]:
            out[:,sl,:12]=a.mean(3).reshape(s,12,B,6).swapaxes(1,2)
            out[:,sl,12:]=out[:,sl,0:1]
        total=(spoken**2).mean((3,5)).reshape(s,12,B).swapaxes(1,2)
        power[:,sl]=total
        spread[:,sl]=total-(full[:,sl,:12]**2).mean(-1)
        maps.append(ref.q.copy())
        prev,actual,base=[np.empty((s,n,B,6)) for _ in range(3)]
        for k in range(t,t+B):
            j=k-t;prev[:,:,j]=last
            b=teachers.level(last.reshape(sn,1,6)).reshape(s,n,6)
            base[:,:,j]=b
            a=cmd[:,:-1,k] if not t else decide(m[:,0,:,j]*(goal[:,:-1,k]-b),m[:,0,:,j]**2)
            act[:,:,k]=a
            v,last=prior.old.step(w,v,gain[:,:-1,k]*a,noise[0][k],eta[:,:-1,k])
            actual[:,:,j]=last
        teachers.observe(*[a.reshape(sn,B,6) for a in [prev,actual,base,act[:,:,sl]]])
        for model in sensory:model.observe()
        ref.update(z,spoken,t>=G)
        src_cost[:,:,sl]=((actual-goal[:,:-1,sl])**2).mean(-1)
        traces.append(digest(m,z,ref.q))
    return dict(teachers=act,sourceCost=src_cost,msg=msg,full=full,power=power,spread=spread,
                maps=np.stack(maps,1),trace=np.array(traces,'V32'))
def controller(env,msg,full,blind=False):
    _,_,gain,goal,cmd,eta,noise,_,_,w=env
    s=len(goal);sk=s*K
    level,reader=Bank(sk,6,6),Bank(sk,6,6)
    r=np.zeros((s,K,6));previous=r.copy()
    action=np.empty(msg.shape,'i1')
    y,base,slope,state=[np.empty_like(msg) for _ in range(4)]
    drives=np.repeat(gain[:,-1,:,None],K,axis=2)
    drives[:,G:,-1]*=-1
    weights=[]
    def batch(a):return a.swapaxes(1,2).reshape(sk,B,6)
    for t in range(0,D,B):
        sl=slice(t,t+B)
        weights.append(digest(level.w,reader.w))
        slope[:,sl]=reader(batch(msg[:,sl])).reshape(s,K,B,6).swapaxes(1,2)
        hist=np.empty((s,B,K,6))
        for k in range(t,t+B):
            if k>G:previous.fill(0.)
            hist[:,k-t]=previous
            state[:,k]=r
            base[:,k]=level(previous.reshape(sk,1,6)).reshape(s,K,6)
            a=cmd[:,-1,k,None] if not t else decide(slope[:,k]*(goal[:,-1,k,None]-base[:,k]),slope[:,k]**2)
            action[:,k]=a
            if k>=G:action[:,k,12]=0
            r,measurement=prior.old.step(1-w,r,drives[:,k]*action[:,k],noise[1][k],eta[:,-1,k,None])
            y[:,k]=measurement
            previous=measurement if not blind or k<G else np.full_like(measurement,np.nan)
        if t<G:
            u=batch(action[:,sl]);h=batch(full[:,sl]);a=batch(y[:,sl]);q=reader(h)
            level.observe(batch(hist),a-u*q)
            reader.observe(h,q+u*(a-batch(base[:,sl])-u*q))
    eps=noise[1].transpose(1,2,0,3,4)
    plus,minus=[prior.old.step(1-w,state,drives*i,eps,eta[:,-1,:,None])[1] for i in [1,-1]]
    return dict(action=action,y=y,base=base,slope=slope,state=state,plus=plus,minus=minus,weights=np.array(weights,'V32'))
def compact(env,p,r):
    vals=dict(**p,**r)
    out={name:vals[name] for name in ['action','teachers','weights','trace']}
    for key,a in vals.items():
        if key not in out:
            assert np.isfinite(a).all()
            out[key+'_sha']=np.array([digest(a)],'V32')
    out['change']=env[7];out['projection']=env[8]
    out['input']=np.array([digest(*env[:6],*env[6])],'V32')
    return out
def run(i):
    start=time.time();env=world(i);p=population(env);r=controller(env,p['msg'],p['full'])
    np.savez_compressed(path(i),**compact(env,p,r))
    print(i,job(i),round(time.time()-start,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
