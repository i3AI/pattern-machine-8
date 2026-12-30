from pathlib import Path
import hashlib,sys,importlib
import numpy as np
from pm8.work import Worker,directed,address,scores,sq
from pm8.consequence import Moments,features,previous,retain,lookup,choose
prior=importlib.import_module('experiments.074.run')
BASE=Path(__file__).resolve().parent
SEEDS=range(87500,87516)
N=3072;B=64;P=12
DOM=['Motion','Tone'];SIZES=(16,64)
NAMES=['Work','Spare','Noise','Switch','Foreign','Random','Known','Blind','Old']
ROUTE=[0,1,2,3,1,1,0,0,3]
def job(i):return SEEDS[i%16],SIZES[i//32],i//16%2
def path(s,n,d):return BASE/'runs'/f'{s}-{n}-{d}.npz'
def read(*par):
    with np.load(path(*par)) as z:r=dict(z)
    r['keep']=np.unpackbits(r['keep'],axis=-1).astype(bool)
    return r
def stream(s,n,d):
    r=np.random.default_rng([s,n,0,74])
    q,_=np.linalg.qr(np.random.default_rng([s,74]).normal(size=(2,2)))
    i=np.arange(N)
    direction=r.choice([-1,1])*np.cumprod(np.where(r.random(N)<.06,-1,1))
    theta=r.uniform(0,2*np.pi)+np.cumsum(1.35*direction+r.normal(0,.12,N))
    u=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    context=u+r.normal(0,.08,u.shape)
    a=prior.unit(r.normal(size=(N,n,2)))
    tag=a@q+r.normal(0,.08,a.shape)
    dot=(a*u[:,None]).sum(2)
    requested=(6*abs(dot)+r.gumbel(size=dot.shape)).argmax(-1)
    signal=dot[i,requested]>0
    def make(m):
        phi=r.uniform(0,2*np.pi,(N,m,1))
        if not d:
            ang=phi+r.uniform(-1,1,(N,m,1))*np.arange(4)
            return np.sqrt(2)*np.stack([np.cos(ang),np.sin(ang)],axis=-1).reshape(N,m,8)
        return np.sqrt(2)*np.sin(phi+r.uniform(.5,3.5,(N,m,1))*np.arange(8)*np.pi/4)
    clean=make(n)
    x=clean+r.normal(0,.08,clean.shape)
    y=np.where(signal[:,None],clean[i,requested],make(1)[:,0])+r.normal(0,.08,(N,8))
    ties=r.random((N,n)).argsort(axis=1).argsort(axis=1)
    commands=prior.unit(r.normal(size=(N,8,8)))
    return dict(context=context,tag=tag,x=x,y=y,ties=ties,commands=commands,requested=requested,signal=signal)

def draw(s,n,d):
    a=stream(s,n,d);other=stream(s,n,1-d)
    # Both streams use the same context, tags and request process.
    for k in ['context','requested','tag','signal']:
        np.testing.assert_array_equal(a[k],other[k])
    for k in a:a[k][1024:2048]=other[k][1024:2048]
    a['repeat']=np.random.default_rng([s,n,75]).random(N)<.5
    a['W']=np.linalg.qr(np.random.default_rng([s,75]).normal(size=(6,6)))[0]
    return a
def block(s,n,d,b,a):
    r=np.random.default_rng([s,n,d,75,b])
    g=slice(b*B,b*B+B);row=np.arange(B);idx=a['requested'][g];change=16<=b<32
    v=prior.unit(r.normal(size=(B,n+1,P,6)))
    rep=a['repeat'][g]
    v[rep]=v[rep,:,:1]
    z=r.normal(size=v.shape);miss=r.normal(0,.02,v.shape[:-1]);noise=r.normal(0,.12,v.shape)
    m=prior.pair(r,(B,n));foreign=prior.pair(r,(B,))
    sensor=prior.pair(r,(B,n))*np.array([[1.6],[.55]])
    new=prior.pair(r,(B,))*np.array([[1.6],[.55]])
    theta=r.uniform(-np.pi,np.pi,B);c=np.cos(theta);t=np.sin(theta)
    rot=np.stack([c,-t,t,c],1).reshape(B,2,2)
    sensor=np.concatenate([sensor,(rot@new if change else sensor[row,idx])[:,None]],axis=1)
    m=np.concatenate([m,m[row,idx,None]],axis=1)
    return dict(v=v,z=z,miss=miss,noise=noise,m=m,foreign=foreign,sensor=sensor,
                sat=bool(d)^change,query=bool(d))
def respond(u,m,sensor,noise,sat):
    x=u@m.swapaxes(-1,-2)
    return (1.5*np.tanh(x) if sat else x)@sensor+noise
def contact(q,w,method,W):
    v=q['v'];u=directed(v,w,q['z'],method)
    y=(u*(v@W)).sum(-1)+q['miss']
    def sense(i,m,sat):
        return respond(u[:,i],m,q['sensor'][:,i],q['noise'][:,i],sat)
    obs=sense(slice(None),q['m'],q['sat'])
    if q['query']!=q['sat']:obs[:,-1]=sense(-1,q['m'][:,-1],q['query'])
    code=address(u,obs)
    sim=scores(code[:,:-1],code[:,-1])
    alt=None
    if method=='Spare':
        alt=sense(-1,q['foreign'],q['query'])
        bad=scores(code[:,:-1],address(u[:,-1],alt))
    return u,y,obs,sim,alt,bad if alt is not None else None
def simulate(s,n,d):
    a=draw(s,n,d);k=n//4
    lag=previous(a['context']);h=np.column_stack((lag,previous(lag)))
    slow=Moments(4,2);policy=Moments(5,7);reader=Moments(5,7)
    workers=[Worker() for _ in range(4)]
    row=np.arange(B);t=row[:,None];log={};old=np.zeros(5)
    for b in range(N//B):
        g=slice(b*B,b*B+B);idx=a['requested'][g]
        q=block(s,n,d,b,a)
        ww=np.stack([o.issue().reshape(6,6) for o in workers])
        err=[];energy=[];sim=[];digest=hashlib.sha256()
        for i,o in enumerate(workers):
            u,y,obs,similar,other,bad=contact(q,ww[i],NAMES[i],a['W'])
            if i==1:foreign=bad
            err.append(((y-1)**2).sum((1,2)));energy.append(sq(u).sum((1,2,3)))
            sim.append(similar)
            for x in [u,y,obs,other]:
                if x is not None:digest.update(x.tobytes())
            o.update(q['v'],u,y)
        sim=np.stack(sim+[foreign],axis=1)
        cw=slow.issue();pw=policy.issue();rw=reader.issue()
        if b==16:old=rw[3].copy()
        forecast=h[g]@cw.T
        feat=features(a['tag'][g],forecast)
        val=(feat@pw.T).transpose(0,2,1)
        val[:,5]=0
        slots=retain(val,a['ties'][g,None],k)
        keep=np.zeros((B,7,n),np.uint8)
        np.put_along_axis(keep,slots,1,axis=-1)
        win=lookup(sim[:,[0,1,2,3,4,1,0]].reshape(-1,n),slots.reshape(-1,1,k)).reshape(B,7)
        win[:,6]=np.where(keep[row,6,idx],idx,-1)
        value=a['x'][g][t,win]*(win>=0)[...,None]
        info=feat[t,win]
        basis=np.zeros((B,9,8))
        basis[:,:7]=value*(info*rw).sum(-1,keepdims=True)
        basis[:,8]=value[:,3]*(info[:,3]@old)[:,None]
        cmd=a['commands'][g]
        choice,pred=choose(basis,cmd)
        actual=cmd[t,choice]
        reward=(actual*a['y'][g,None]).sum(2)
        dot=(actual[:,:7]*value).sum(2)
        gain=reward[:,:7]**2-(reward[:,:7]-dot)**2
        credit=(slots==win[...,None])*gain[...,None]
        stored=feat[t[:,:,None],slots]
        slow.learn(np.broadcast_to(h[g],(2,B,4)),a['context'][g].T)
        policy.learn(stored.transpose(1,0,2,3).reshape(7,-1,5),credit.transpose(1,0,2).reshape(7,-1))
        reader.learn((info*dot[...,None]).transpose(1,0,2),reward[:,:7].T)
        for key,z in dict(ww=ww,cw=cw,pw=pw,rw=rw,forecast=forecast,digest=np.frombuffer(digest.digest(),np.uint8),
            sim=sim.astype('f'),work=np.stack(err,1),energy=np.stack(energy,1),keep=np.packbits(keep,axis=-1),
            win=win.astype('b'),choice=choice.astype('b'),pred=pred,reward=reward).items():
            log.setdefault(key,[]).append(z)
    return {k:np.stack(z) if k in ('ww','cw','pw','rw','digest') else np.concatenate(z) for k,z in log.items()}
if __name__=='__main__':
    par=job(int(sys.argv[1]))
    np.savez_compressed(path(*par),**simulate(*par))
    print(*par,flush=True)
