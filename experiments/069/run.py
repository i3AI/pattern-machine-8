from pathlib import Path
import numpy as np
import sys
from pm8.handoff import *
BASE=Path(__file__).resolve().parent
SEEDS=range(86900,86916)
JOBS=[(p,c) for p in (12,32) for c in ('Shared','Separate')]
C,F,G,H,N=1536,3072,4608,6656,7168
TICKS=np.array([G,G+32,G+39,G+64,G+71,G+512,G+1024,G+1056,H-32,H-1,H,H+7,N-1])

def draw(s,p,i):
    rng=np.random.default_rng([s,p,69,i])
    k=4+2*((s-86900+i)%3)
    ortho=lambda d:np.linalg.qr(rng.normal(size=(d,d)))[0]
    motor=ortho(p)[:,:k];sense=ortho(p)
    panel=np.zeros((p,8));panel[:k]=ortho(8)[:k]
    frame=ortho(k)
    rot=np.zeros((k,k))
    for j,angle in enumerate(rng.uniform(np.pi/3,2*np.pi/3,k//2)):
        a,b=np.cos(angle),np.sin(angle)
        rot[2*j:2*j+2,2*j:2*j+2]=[[a,b],[-b,a]]
    q=frame@rot@frame.T
    motors=np.zeros((3,p,p))
    motors[:,:,:k]=np.stack((motor,motor@q,motor@q.T))
    active=np.arange(p)<k
    sign=rng.choice([-1,1])*np.cumprod(np.where(rng.random(N)<1/64,-1,1))
    return dict(sense=sense,panel=panel,motors=motors,active=active,sign=sign,
                init=rng.normal(size=p)*(~active),eps=rng.normal(size=(N,p))*np.where(active,.2,np.sqrt(1-.99**2)),
                nx=rng.normal(0,.04,(N+1,p)),ny=rng.normal(0,.04,(N+1,8)),u=.4*rng.choice([-1.,1.],(G,p)),
                goal=np.repeat(.7*rng.choice([-1.,1.],((N-G)//8,8)),8,axis=0))

def path(s,p,c):return BASE/'runs'/f'{s}-{p}-{c}.npz'
def load(s,p,c):
    with np.load(path(s,p,c)) as f:return dict(f)
def batch(p,c,hide=False):
    records=[draw(s,p,i) for s in SEEDS for i in [0,1]]
    a={k:np.stack([r[k] for r in records]) for k in records[0]}
    if hide:a['ny'][:,C:]=np.nan
    m=len(records);arm=np.arange(m)%2
    if c=='Shared':a['sign'][1::2]=a['sign'][::2]
    enabled=lambda t:np.full(m,True) if t<G or t>=H else arm==((t-G)//32%2)
    idx=np.arange(m)
    z=a['init'][:,None,:].copy()
    prev=np.zeros_like(z)
    def obs(t):return z@a['sense']+a['nx'][:,None,t]
    def target(t):return z@a['panel']+a['ny'][:,None,t]
    def move(t):
        bg=np.where(arm[:,None,None]==0,.9*z,1.45*z-.72*prev)
        base=np.where(a['active'][:,None],bg,.99*z)+a['eps'][:,None,t]
        return base,a['motors'][:,0] if t<C else a['motors'][idx,np.where(a['sign'][:,t]>0,1,2)]
    x=np.empty((m,F+1,p));y=np.empty((m,C,8))
    for t in range(F):
        x[:,t]=obs(t)[:,0]
        if t<C:y[:,t]=target(t)[:,0]
        base,motor=move(t)
        prev,z=z,base+a['u'][:,t:t+1]@motor
    x[:,F]=obs(F)[:,0]
    basis,b,reader=calibrate(x,y,a['u'])
    d=b.shape[1]
    code=x@b.swapaxes(1,2)
    v=a['u'][:,C:F]@basis
    channels=fit_channels(code[:,C:],v)
    aa=(v[:,:,:,None]*np.diff(code[:,C:],axis=1)[:,:,None,:]).reshape(m,-1,8,d*d).mean(2)
    pp=code[:,C+1:].reshape(m,-1,8,d).mean(2)
    slow=np.stack(messages(aa,pp,channels),axis=-1)
    latest=np.repeat(slow[:,-1:, :],M,axis=1)
    old=np.repeat(code[:,F-1:F],M,axis=1)
    now=np.repeat(code[:,F:F+1],M,axis=1)
    z=np.repeat(z,M,axis=1);prev=np.repeat(prev,M,axis=1)
    fit=Bank(m*M,4*d,d)
    loss=np.zeros((m,N-G,M,2));cmd=np.empty((m,N-G,M,p))
    context=np.empty((m,N-G,M));fork=np.zeros((m,N-G))
    logs={k:[] for k in ('x','y','pred','local','altcmd','prior','code')}
    before=enabled(F-1)
    for t in range(F,N):
        on=enabled(t)
        if t%32==0:
            inp=[];out=[]
            w=fit.w.reshape(m,M,4*d+1,d)
        if t%8==0:
            active=np.zeros((m,M,d,d));passive=np.zeros_like(now)
        signal=route(latest,~before,a['sign'][:,t])
        if t<G:u=np.broadcast_to(a['u'][:,None,t],(m,M,p))
        else:
            goal=a['goal'][:,None,t-G]
            u,idle,effect=decide(w,basis[:,None],reader[:,None],now,old,goal,signal)
            u[~on]=0;u[:,6]=0
            alt=decide(w[:,0],basis,reader,now[:,0],old[:,0],goal[:,0],latest[:,0,0])[0]
            alt[~on]=0
            cmd[:,t-G]=u;context[:,t-G]=signal
        v=u@basis
        base,motor=move(t)
        if t>=G:
            altstate=base[:,0]+rows(alt,motor)
            alty=rows(altstate,a['panel'])+a['ny'][:,t+1]
            fork[:,t-G]=((alty-goal[:,0])**2).mean(1)+.05*(alt**2).mean(1)*p/8
        prev,z=z,base+u@motor
        nxt=project(obs(t+1),b[:,None])
        if t>=G:
            pred=(idle+rows(v,effect))@reader[:,1:]+reader[:,:1]
            pred[:,6]=0
            truth=target(t+1)
            loss[:,t-G,:,0]=((truth-goal)**2).mean(2)+.05*(u*u).sum(2)/8
            loss[:,t-G,:,1]=((truth-pred)**2).mean(2)
            if t in TICKS:
                for k,value in zip(logs,(prev@a['sense']+a['nx'][:,None,t],truth,pred,latest,alt,idle,now)):
                    logs[k].append(value.copy())
        inp.append(np.concatenate((now,old,v,v*signal[...,None]),axis=-1));out.append(nxt)
        active+=v[...,None]*(nxt-now)[:,:,None,:];passive+=nxt
        old,now=now,nxt
        if t%8==7:
            update=np.stack(messages(active.reshape(m,M,-1)/8,passive/8,channels),axis=-1)
            latest[on]=update[on]
            before=on
        if t%32==31:
            pack=lambda a:np.stack(a,axis=2).reshape(m*M,32,-1)
            fit.observe(pack(inp),pack(out))
    arrays=dict(cmd=cmd,loss=loss,context=context,fork=fork,slow=slow,basis=basis,b=b,reader=reader,
                act_axis=channels[0][0],act_bias=channels[0][1],sense_axis=channels[1][0],sense_bias=channels[1][1],
                **{k:np.stack(v,axis=1) for k,v in logs.items()})
    for i,s in enumerate(SEEDS):
        yield dict(seed=s,p=p,c=c,**{k:v[2*i:2*i+2] for k,v in arrays.items()})
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for r in batch(p,c):np.savez_compressed(path(r['seed'],p,c),**r)
    print(p,c,'saved',flush=True)
