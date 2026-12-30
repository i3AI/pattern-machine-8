from pathlib import Path
import sys,importlib,hashlib
import numpy as np
from pm8.ongoing import segments,encode,summarize,compete,design,statistics,prefix
from pm8.work import Worker,directed
from pm8.retention import Moments,previous
prior=importlib.import_module('experiments.076.run')
BASE=Path(__file__).resolve().parent
SEEDS=range(87700,87712);SIZES=(8,32);DOM=['Motion','Tone']
N=6144;B=64;T=N*12;S=len(SEEDS)
NAMES=['Live','Recent','Clock','Given','Foreign','Flag','Trust','Local','Blind','Old']
def job(i):return SIZES[i//2],i%2
def path(s,k,d):return BASE/'runs'/f'{s}-{k}-{d}.npz'
def read(*par):
    with np.load(path(*par)) as f:return dict(f)
def draw(s,k,d):
    r=np.random.default_rng([s,k,77])
    W=np.linalg.qr(r.normal(size=(6,6)))[0];Q=np.linalg.qr(r.normal(size=(2,2)))[0]
    sign=r.choice([-1,1])*np.cumprod(np.where(r.random(N)<.06,-1,1))
    theta=r.uniform(0,2*np.pi)+np.cumsum(.32*sign+r.normal(0,.04,N))
    direction=np.stack([np.cos(theta),np.sin(theta)],1)
    context=direction+r.normal(0,.08,direction.shape)
    end=r.integers(16,37,size=T//16+1).cumsum()
    end=end[:np.searchsorted(end,T)+1];L=len(end)
    start=np.r_[0,end[:-1]];length=end-start
    tags=r.normal(size=(end[-1],2))
    aggregate=prior.unit(np.add.reduceat(tags,start,axis=0))
    alignment=(aggregate*direction[np.minimum(N,end//12)-1]).sum(1)
    coin=r.random(L);draws=r.random(L)
    ids=np.arange(L);prev=np.full(L,-1);latest=np.ones(L,bool);visits=np.ones(L,int)
    for j in range(4,L):
        if coin[j]<.5:continue
        lo=max(0,j-4*k)
        eligible=lo+np.flatnonzero(latest[lo:j-3])
        if len(eligible):
            c=np.exp(5*alignment[eligible]).cumsum()
            p=eligible[np.searchsorted(c,draws[j]*c[-1])]
            latest[p]=False;prev[j]=p;ids[j]=ids[p];visits[j]=visits[p]+1
    obj=np.repeat(np.arange(L),length)[:T]
    cur=obj[11::12];p=prev[cur]
    middle=(np.arange(end[-1])>=T//3)&(np.arange(end[-1])<2*T//3)
    tone=middle^bool(d)
    # Match underlying phase and rate across orders.
    state=r.bit_generator.state
    motion=prior.content(r,(end[-1],),False)
    r.bit_generator.state=state
    x=np.where(tone[:,None],prior.content(r,(end[-1],),True),motion)
    value=np.add.reduceat(x,start,axis=0)/np.sqrt(length)[:,None]
    payload=np.column_stack([tags[:T]@Q,x[:T]])+r.normal(0,.08,(T,10))
    cue=r.normal(size=(N,8));hidden=r.normal(size=(L,8))
    target=.5*cue+np.where((p>=0)[:,None],value[p],hidden[cur])+r.normal(0,.08,(N,8))
    opts=prior.unit(r.normal(size=(N,8,8)))
    v=prior.unit(r.normal(size=(T,6)));z=r.normal(size=v.shape);miss=r.normal(0,.02,T)
    motor=prior.pair(r,(L,));sensor=prior.pair(r,())*np.array([[1.6],[.55]])
    new=prior.pair(r,(L,))*np.array([[1.6],[.55]])
    theta=r.uniform(-np.pi,np.pi,L);c=np.cos(theta);t=np.sin(theta)
    test=np.stack([c,-t,t,c],1).reshape(L,2,2)@new
    noise=r.normal(0,.12,(T,6))
    return dict(W=W,Q=Q,context=context,direction=direction,end=end,ids=ids,prev=prev,visit=visits,cur=cur,obj=obj,
                payload=payload,cue=cue,target=target,opts=opts,v=v,z=z,miss=miss,motor=motor,sensor=sensor,
                test=test,noise=noise,tone=tone[:T],hidden=hidden,value=value,align=alignment,coin=coin,draws=draws)
def experience(a):
    worker=Worker();slow=Moments(4,2)
    u=np.empty((T,6));work=np.empty(T);forecast=np.empty((N,2));ww=[];cw=[]
    lag=previous(a['context']);h=np.column_stack([lag,previous(lag)])
    for j in range(0,N,B):
        g=slice(j,j+B);f=slice(j*12,(j+B)*12);v=a['v'][f]
        w=worker.issue().reshape(6,6);c=slow.issue();ww.append(w);cw.append(c)
        forecast[g]=h[g]@c.T
        u[f]=directed(v,w,a['z'][f],'Spare')
        work[f]=(u[f]*(v@a['W'])).sum(1)+a['miss'][f]
        worker.update(v,u[f],work[f]);slow.learn(np.broadcast_to(h[g],(2,B,4)),a['context'][g].T)
    e=(a['motor'][a['ids'][a['obj']]]*u[:,None]).sum(-1)
    e[a['tone']]=1.5*np.tanh(e[a['tone']])
    y=e@a['sensor'];g=slice(T//3,2*T//3)
    y[g]=(e[g,:,None]*a['test'][a['obj'][g]]).sum(1)
    y+=a['noise']
    return u,work,y,forecast,np.array(ww),np.array(cw)
def prepare(s,k,d):
    a=draw(s,k,d);u,wo,y,fc,ww,cw=experience(a)
    g=statistics(u[None],y[None]);sums=prefix(a['payload'][None])[0]
    cuts=segments(g,y[None])
    ends=[cuts,np.arange(26,T,26),a['end'][a['end']<=T]]
    tables=[summarize(g[0],sums,fc,e) for e in ends]
    time=12*np.arange(1,N+1);addr=encode(g[0],np.maximum(0,time-16),time)
    arrival=np.zeros((N,3),int)
    for i,e in enumerate(ends):
        at=(e+19)//12
        assert len(np.unique(at))==len(at)
        arrival[at[at<N],i]=np.arange(1,1+(at<N).sum())
    cur=a['cur'];want=a['prev'][cur]
    pay=(a['opts']*a['target'][:,None]).sum(2)
    log=dict(ww=ww,cw=cw,forecast=fc,cuts=cuts,work=((wo-1)**2).reshape(N,12).sum(1),
             energy=(u*u).reshape(N,-1).sum(1),pay=pay,cur=cur,prev=want,visit=a['visit'][cur],
             ends=a['end'],ids=a['ids'],arrivals=arrival)
    dig=hashlib.sha256()
    for v in [u,wo,y,a['payload'],addr,*tables]:dig.update(v.tobytes())
    log['digest']=np.frombuffer(dig.digest(),np.uint8)
    return log,tables,a['cue'],a['opts'],arrival,addr
def simulate(k,d):
    data=[prepare(s,k,d) for s in SEEDS]
    width=max(len(t) for z in data for t in z[1])
    records=np.zeros((S,4,width,51))
    for i,z in enumerate(data):
        for j,l in enumerate([0,0,1,2]):
            tab=z[1][l];records[i,j,:len(tab)]=tab
    records=records.reshape(-1,width,51)
    cue,opts,arr,query=[np.stack([z[j] for z in data]) for j in range(2,6)]
    pay,prev=[np.stack([z[0][key] for z in data]) for key in ['pay','prev']]
    arr=arr[:,:,[0,0,1,2]]
    policy=Moments(5,S*4);reader=Moments(4,S*8)
    ids=np.zeros((S*4,k),int);old=np.zeros((S,4));logs={}
    rows=np.arange(S)[:,None];tick=np.arange(B)[None];a4=np.arange(S*4)
    for offset in range(0,N,B):
        h=slice(offset,offset+B)
        pw=policy.issue();pw[1::4]=0
        rw=reader.issue().reshape(S,8,4)
        if offset==2048:old=rw[:,0].copy()
        retained=[]
        for j in range(offset,offset+B):
            ids=compete(ids,arr[:,j].ravel(),records,pw,12*(j+1),k)
            retained.append(ids.reshape(S,4,k))
        slots=np.stack(retained,axis=1)
        table=records.reshape(S,4,width,51)[rows[:,:,None,None],np.arange(4)[None,None,:,None],slots]
        sim=(table[:,:,:, :,2:38]*query[:,h,None,None,:]).sum(-1)
        sim[:,:,3]=(slots[:,:,3]==(prev[:,h,None]+1))&(prev[:,h,None]>=0)
        sim[slots==0]=-1
        foreign=(table[:,:,0,:,2:38]*np.roll(query[:,h],1,axis=0)[:,:,None]).sum(-1)
        foreign[slots[:,:,0]==0]=-1
        allsim=np.concatenate([sim,foreign[:,:,None]],axis=2)
        win=np.where(allsim.max(-1)>=.65,allsim.argmax(-1),-1)
        win=np.concatenate([win,np.where(prev[:,h,None]>=0,win[:,:,:1],-1),win[:,:,:1],-np.ones((S,B,1),int)],2)
        route=[0,1,2,3,0,0,0,0]
        conf=np.where(win>=0,allsim[:,:,[0,1,2,3,4,0,0,0]].max(-1),0)
        x=table[rows[:,:,None],tick[:,:,None],route,win,38:46]*(win>=0)[...,None]
        phi=design(cue[:,h],x,conf,opts[:,h])
        estimate=(phi*rw[:,None,:,None,:]).sum(-1)
        estimate[:,:,6]+=phi[:,:,6,:,1]
        oldpred=(phi[:,:,0]*old[:,None,None,:]).sum(-1)
        est=np.concatenate([estimate,np.zeros_like(oldpred[:,:,None]),oldpred[:,:,None]],2)
        choice=est.argmax(-1);pred=est.max(-1)
        reward=pay[rows[:,:,None],np.arange(offset,offset+B)[None,:,None],choice]
        issued=phi[rows[:,:,None],tick[:,:,None],np.arange(8),choice[:,:,:8]]
        residual=reward[:,:,:4]-rw[:,None,:4,0]*issued[:,:,:4,0]
        dot=issued[:,:,:4,1];benefit=residual**2-(residual-dot)**2
        credit=(win[:,:,:4,None]==np.arange(k))*benefit[...,None]
        y=reward[:,:,:8].copy();y[:,:,6]-=issued[:,:,6,1]
        issued[:,:,6,1:]=0
        reader.learn(issued.transpose(0,2,1,3).reshape(-1,B,4),y.transpose(0,2,1).reshape(-1,B))
        policy.learn(table[...,46:].transpose(0,2,1,3,4).reshape(-1,B*k,5),credit.transpose(0,2,1,3).reshape(-1,B*k))
        for key,z in dict(pw=pw.reshape(S,4,5),rw=rw,slots=slots.astype('h'),win=win.astype('b'),
                          conf=conf,choice=choice.astype('b'),pred=pred,reward=reward).items():
            logs.setdefault(key,[]).append(z)
    for i,s in enumerate(SEEDS):
        r=data[i][0]
        for name,v in logs.items():
            r[name]=(np.stack if name in ('pw','rw') else np.concatenate)([x[i] for x in v])
        np.savez_compressed(path(s,k,d),**r)
    print(k,d,flush=True)
if __name__=='__main__':simulate(*job(int(sys.argv[1])))
