import time,sys,json,importlib,copy
from pathlib import Path
import numpy as np
from pm8.consumers import Consumer,products,contributions
from pm8.requests import decide
from pm8.glimpse import digest
old=importlib.import_module("experiments.091.run")
HERE=Path(__file__).resolve().parent
REPEAT='--repeat' in sys.argv
BASE=HERE/'repeat' if REPEAT else HERE
D,B,G=old.D,old.B,old.G
CHANGES=old.CHANGES
CASES=old.CASES
SCENES=['Together','Stagger','Local']
LABELS=['Store3','Queue3','Store12','Queue12']
NAMES=['Return','Private','Hold','Shift','Sense','Idle']
IDS=[0,1,2,3,4,12]
SEEDS=np.arange(89200,89216)
def job(i):
    return SEEDS[i%4*4:i%4*4+4],(3,12)[i//24],CASES[i//12%2],SCENES[i//4%3]
def read(i,folder='runs'):
    with np.load(BASE/folder/f'{i:02d}.npz') as f:return dict(f)
def inputs(seed,N,c,together):
    rng=np.random.default_rng([seed,62,N])
    w=CASES.index(c)
    change=np.repeat(CHANGES,N//3)[rng.permutation(N)]
    if together=="Together":change[:]=2816
    if together=="Local":change[:]=D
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

def helper(i):
    seeds,n,c,scene=job(i)
    def one(seed):
        # Reuse the simulator's signs only to generate the helper's motor gains.
        r=np.random.default_rng([seed,62,n]);r.permutation(n)
        order=r.permutation(3);polarity=r.choice([-1,1],3)
        signs=np.empty((D,3));signs[0]=r.choice([-1,1],3)
        flip=np.where(r.random(signs.shape)<.12,-1,1)
        for t in range(1,D):signs[t]=signs[t-1,order]*polarity*flip[t]
        r=np.random.default_rng([92,seed,n])
        axes=np.empty((6,3))
        for j in [0,3]:
            v=r.permutation(3)
            axes[j:j+3]=.75*np.eye(3)[v]*r.choice([-1,1],(3,1))+.25*np.eye(3)[np.roll(v,1)]*r.choice([-1,1],(3,1))
        g=1.5*signs@axes.T
        if scene=='Local':g[2816:]*=-1
        goal=r.choice([-.7,.7],(D,6))
        cmd=r.choice([-1,1],(B,6)).astype('i1')
        eta=r.normal(0,.05,(D,6))
        size=(D,8,1,6)
        eps=r.random(size) if c=='Queue' else r.normal(0,.13,size)
        return g,goal,cmd,eta,eps,axes
    g,goal,cmd,eta,eps,axes=map(np.stack,zip(*map(one,seeds)))
    return g,goal,cmd,eta,eps.transpose(1,2,0,3,4),axes

def feedback(p,h,w):
    gain,goal,cmd,eta,eps,_=h
    s=len(gain)
    learner=Consumer(s*2,6,6)
    action=np.zeros((s,D,3,6),'i1')
    y=np.empty_like(action,dtype=float)
    slopes=np.empty((s,D,2,6));forecast=np.empty((s,D,2))
    msg=np.broadcast_to(p['msg'][:,:,0:1],(s,D,6,6)).copy()
    state=np.zeros((s,3,6))
    total=[];reverse=[];shadow=[]
    def batch(x):return x.swapaxes(1,2).reshape(s*2,B,6)
    def unbatch(x):return x.reshape(s,2,B,6).swapaxes(1,2)
    delivered=None
    for t in range(0,D,B):
        j=slice(t,t+B)
        early=batch(p['msg'][:,j,:2]);full=batch(p['full'][:,j,:2])
        if t==G:
            keep=learner.total.w[::2].copy()
            shift=copy.deepcopy(learner.total)
        total.append(learner.total.w.copy())
        reverse.append(learner.reverse.w.copy())
        f,z=learner.predict(early,full)
        if t>=G:
            shadow.append(shift.w[::2].copy())
            fresh=unbatch(learner.reverse(f))
            msg[:,j,0]=fresh[:,:,0];msg[:,j,4]=fresh[:,:,1]
            for k,weights in [(2,keep),(3,shift.w[::2])]:
                h0=contributions(early[::2],weights)
                msg[:,j,k]=h0@learner.reverse.w[::2,1:]+learner.reverse.w[::2,:1]
        slopes[:,j]=unbatch(f)
        a=action[:,j,:2]
        a[:]=decide(slopes[:,j]*goal[:,j,None],slopes[:,j]**2) if t >= (2 if REPEAT else 1)*B else cmd[:,:,None]
        forecast[:,j]=(slopes[:,j]*a).sum(-1)+learner.total.w[:,0,0].reshape(s,1,2)
        for k in range(t,t+B):
            state,y[:,k]=old.prior.old.step(w,state,gain[:,k,None]*action[:,k],eps[k],eta[:,k,None])
        if t>=G:
            stored,u=learner.waiting
            shift.observe(products(np.roll(stored,13,axis=1),u),delivered)
        train=(z,np.repeat(full[::2],2,axis=0)) if t<G else None
        learner.finish(full,batch(a),delivered,train)
        delivered=batch(y[:,j,:2]).sum(-1,keepdims=True)
    return dict(helper=action,levels=y,slopes=slopes,forecast=forecast,msg=msg,
        total=np.stack(total),reverse=np.stack(reverse),shadow=np.stack(shadow))
def beneficiary(env,p,f,blind=False):
    msg=np.repeat(p['msg'][:,:,:1],old.K,axis=2)
    msg[:,:,IDS]=f['msg']
    full=np.broadcast_to(p['full'][:,:,:1],msg.shape)
    r=old.controller(env,msg,full,blind)
    return {k:a[:,:,IDS] if k!='weights' else a for k,a in r.items()}

def compact(env,h,p,f,r):
    out=dict(teachers=p['teachers'],trace=p['trace'],change=env[7],action=r['action'],weights=r['weights'],
             helper=f['helper'],total=f['total'],reverse=f['reverse'],shadow=f['shadow'],
             receipts=f['levels'][:,:,:2].sum(-1))
    def stamp(key,*x):out[key+'_sha']=np.array([digest(*x)],'V32')
    stamp('input',*env[:6],*env[6],env[8],*h)
    for name,vs in [('sources',p),('feedback',f),('reader',r)]:
        for k,v in vs.items():
            if k not in out:
                assert np.isfinite(v).all()
                stamp(name+'_'+k,v)
    return out

def simulate(i,blind=False):
    env=world(i);h=helper(i);p=old.population(env)
    f=feedback(p,h,env[-1]);r=beneficiary(env,p,f,blind)
    return env,h,p,f,r

if __name__=='__main__':
    i=int(sys.argv[1]);start=time.time()
    out=compact(*simulate(i))
    np.savez_compressed(BASE/'runs'/f'{i:02d}.npz',**out)
    print('run',i,round(time.time()-start,1),flush=True)
