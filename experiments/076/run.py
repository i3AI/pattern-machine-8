from pathlib import Path
import numpy as np
import sys,hashlib,importlib
from pm8.interval import statistics,prefix,gains,peaks,edges,select,match
from pm8.work import Worker, directed, address
from pm8.retention import Moments,previous
from pm8.consequence import choose
prior=importlib.import_module('experiments.075.run')
pair=prior.prior.pair;unit=prior.prior.unit
BASE=Path(__file__).resolve().parent
N=1536;B=64;SEEDS=range(87600,87612);SIZES=(16,64);DOM=['Motion','Tone']
NAMES=['Effect','Sight','Earlier','Clock','Rolling','Given','Random','Blind','Old']
def path(s,n,d):return BASE/'runs'/f'{s}-{n}-{d}.npz'
def job(i):return SEEDS[i%12],SIZES[i//24],i//12%2
def read(*par):
    with np.load(path(*par)) as f:return dict(f)
def draw(s,n):
    r=np.random.default_rng([s,n,76])
    W=np.linalg.qr(r.normal(size=(6,6)))[0]
    Q=np.linalg.qr(r.normal(size=(2,2)))[0]
    sign=r.choice([-1,1])*np.cumprod(np.where(r.random(N)<.06,-1,1))
    theta=r.uniform(0,2*np.pi)+np.cumsum(1.35*sign+r.normal(0,.12,N))
    direction=np.stack([np.cos(theta),np.sin(theta)],1)
    context=direction+r.normal(0,.08,direction.shape)
    delta=r.integers(-8,9,size=(N,n//2))
    lengths=20+r.permuted(np.column_stack([delta,-delta]),axis=1)
    lag=previous(context)
    return dict(W=W,Q=Q,direction=direction,context=context,end=lengths.cumsum(1),
                h=np.column_stack([lag,previous(lag)]))
def content(r,shape,tone):
    phi=r.uniform(0,2*np.pi,(*shape,1))
    rate=r.uniform(size=phi.shape)
    if tone:return np.sqrt(2)*np.sin(phi+(.5+rate*3)*np.arange(8)*np.pi/4)
    a=phi+(rate*2-1)*np.arange(4)
    return np.sqrt(2)*np.stack([np.cos(a),np.sin(a)],-1).reshape(*shape,8)
def block(s,n,d,b,a):
    r=np.random.default_rng([s,n,76,b])
    T=n*20;row=np.arange(B);g=slice(B*b,B*(b+1))
    change=8<=b<16;tone=bool(d)^change
    end=a['end'][g];start=np.column_stack([np.zeros(B,int),end[:,:-1]])
    tags=r.normal(size=(B,T,2));x=content(r,(B,T),tone)
    it=prefix(tags);tag=unit(it[row[:,None],end]-it[row[:,None],start])
    dot=(tag*a['direction'][g,None]).sum(-1)
    ix=(6*abs(dot)+r.gumbel(size=dot.shape)).argmax(1)
    useful=dot[row,ix]>0
    l=start[row,ix];h=end[row,ix];z=prefix(x)
    value=(z[row,h]-z[row,l])/np.sqrt(h-l)[:,None]
    target=np.where(useful[:,None],value,content(r,(B,),tone))+r.normal(0,.08,(B,8))
    payload=np.concatenate([tags@a['Q'],x],-1)+r.normal(0,.08,(B,T,10))
    opts=unit(r.normal(size=(B,8,8)))
    v=unit(r.normal(size=(B,T+20,6)));noise=r.normal(size=v.shape)
    miss=r.normal(0,.02,size=v.shape[:2]);reading=r.normal(0,.12,size=v.shape)
    motor=pair(r,(B,n));sensor=pair(r,(B,))*np.array([[1.6],[.55]])
    new=pair(r,(B,))*np.array([[1.6],[.55]])
    theta=r.uniform(-np.pi,np.pi,B);c=np.cos(theta);t=np.sin(theta)
    test=np.stack([c,-t,t,c],1).reshape(B,2,2)@new if change else sensor
    ties=r.random((B,T))
    return dict(v=v,z=noise,miss=miss,reading=reading,motor=motor,sensor=sensor,test=test,
        payload=payload,target=target,opts=opts,ix=ix,truth=np.stack([l,h],-1),useful=useful,
        ties=ties,end=end,tone=tone,query=bool(d))
def move(q,w,W):
    u=directed(q['v'],w,q['z'],'Spare')
    work=(u*(q['v']@W)).sum(-1)+q['miss']
    length=np.diff(q['end'],axis=1,prepend=0)
    m=np.repeat(q['motor'].reshape(-1,2,6),length.ravel(),axis=0).reshape(B,-1,2,6)
    x=(m*u[:,:-20,None]).sum(-1)
    y=(1.5*np.tanh(x) if q['tone'] else x)@q['sensor']
    req=prior.respond(u[:,-20:],q['motor'][np.arange(B),q['ix']],q['test'],q['reading'][:,-20:],q['query'])
    return u,work,y+q['reading'][:,:-20],req
def simulate(s,n,d):
    a=draw(s,n);k=n//4;T=n*20
    worker=Worker();policy=Moments(5,7);reader=Moments(5,7);slow=Moments(4,2)
    log={};row=np.arange(B)[:,None];arm=np.arange(7)[None]
    clock=np.broadcast_to(np.arange(20,T+1,20),(B,n))
    rolling=np.broadcast_to(np.arange(20,T+1,4),(B,T//4-4))
    last=np.arange(12,T-11,4)%20==0
    old=np.zeros(5)
    for b in range(N//B):
        g=slice(b*B,b*B+B);q=block(s,n,d,b,a)
        ww=worker.issue().reshape(6,6);cw=slow.issue();pw=policy.issue();rw=reader.issue()
        if b==8:old=rw[0].copy()
        forecast=a['h'][g]@cw.T
        u,work,y,req=move(q,ww,a['W'])
        stats=statistics(u[:,:T],y);sums=prefix(q['payload'])
        effect,sight=gains(stats,y)
        mask=peaks(effect);smask=peaks(sight)
        earlier=np.vstack([last,mask[:-1]]);last=mask[-1].copy()
        ends=[edges(mask,T),edges(smask,T),edges(earlier,T),clock,rolling,q['end']]
        ends.append(ends[0])
        count=np.column_stack([(e<T).sum(1)+1 for e in ends])
        picks=[select(e,sums,pw[i],forecast,q['ties'],k,i==4,i==6) for i,e in enumerate(ends)]
        left,right,design,content0=[np.stack(z,1) for z in zip(*picks)]
        sim=match(stats,address(u[:,T:],req),left,right)
        win=np.where(sim.max(2)>=.65,sim.argmax(2),-1)
        x=content0[row,arm,win]*(win>=0)[...,None];info=design[row,arm,win]
        basis=np.zeros((B,9,8));basis[:,:7]=x*(info*rw).sum(-1,keepdims=True)
        basis[:,8]=x[:,0]*(info[:,0]@old)[:,None]
        choice,pred=choose(basis,q['opts'])
        actual=q['opts'][row,choice]
        reward=(actual*q['target'][:,None]).sum(-1)
        dot=(actual[:,:7]*x).sum(2)
        gain=reward[:,:7]**2-(reward[:,:7]-dot)**2
        credit=(win[...,None]==np.arange(k))*gain[...,None]
        worker.update(q['v'],u,work)
        slow.learn(np.broadcast_to(a['h'][g],(2,B,4)),a['context'][g].T)
        design=design*(right>left)[...,None]
        policy.learn(design.transpose(1,0,2,3).reshape(7,-1,5),credit.transpose(1,0,2).reshape(7,-1))
        reader.learn((info*dot[...,None]).transpose(1,0,2),reward[:,:7].T)
        digest=hashlib.sha256()
        for v in (u,work,y,req,q['payload'],effect,sight,sim):digest.update(v.tobytes())
        for key,v in dict(ww=ww,cw=cw,pw=pw,rw=rw,forecast=forecast,digest=np.frombuffer(digest.digest(),np.uint8),
                work=((1-work)**2).sum(1),energy=(u*u).sum((1,2)),count=count.astype('h'),
                mask=np.packbits(np.stack([mask,smask],1),axis=2),left=left.astype('h'),right=right.astype('h'),
                sim=sim.astype('f'),win=win.astype('b'),choice=choice.astype('b'),pred=pred,reward=reward,
                useful=q['useful'],truth=q['truth'].astype('h'),pay=(q['opts']*q['target'][:,None]).sum(-1)).items():
            log.setdefault(key,[]).append(v)
    return {k:np.stack(v) if k in ('ww','cw','pw','rw','digest') else np.concatenate(v) for k,v in log.items()}
if __name__=='__main__':
    par=job(int(sys.argv[1]));np.savez_compressed(path(*par),**simulate(*par));print(*par,flush=True)
