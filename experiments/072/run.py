from pathlib import Path
import sys
import numpy as np
from pm8.compose import *
BASE=Path(__file__).resolve().parent
SEEDS=range(87200,87216)
JOBS=[(p,c) for p in (18,36) for c in ('Drift','Ring')]
C,G,N,T=1536,2304,5376,2688
LABELS=['A','B','C','D','BC','BD','CD','BCD','X']
ORDER=np.array([0,1,2,3,1,2,0,4,5,6,7,8,3,0])

def draw(s,p):
    rng=np.random.default_rng([int(s),p,72])
    k=p//3;h=8 if p==18 else 16
    def ortho(d):
        q,r=np.linalg.qr(rng.normal(size=(d,d)))
        return q*np.sign(np.diag(r))
    motor=ortho(p)[:,:k];sense=ortho(p)
    panel=np.zeros((p,h));panel[:k]=ortho(h)[:k]
    axes=ortho(k)
    singles=[]
    for g in range(3):
        q=np.eye(k)
        for i in range(g*k//3,(g+1)*k//3,2):
            a=rng.uniform(100,160)*np.pi/180*rng.choice([-1,1])
            q[i:i+2,i:i+2]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
        singles.append(axes@q@axes.T)
    maps=np.zeros((13,p,p));maps[0,:,:k]=motor
    for j,letters in enumerate(LABELS[1:8],1):
        r=motor.copy()
        for letter in letters:r=r@singles['BCD'.index(letter)]
        maps[j,:,:k]=r
    for j in range(8,13):maps[j,:,:k]=motor@ortho(k)
    limits=np.arange(15)*384
    limits[1:-1]+=rng.integers(-48,49,13)
    limits[7]=T
    setting=np.repeat(ORDER,np.diff(limits))
    scale=np.where(np.arange(p)<k,.2,np.sqrt(1-.99**2))
    return dict(maps=maps,sense=sense,panel=panel,limits=limits,setting=setting,
                init=rng.normal(size=p)*(np.arange(p)>=k),eps=rng.normal(size=(G+N,p))*scale,
                nx=rng.normal(0,.04,(G+N+1,p)),ny=rng.normal(0,.04,(G+N+1,h)),
                u=.4*rng.choice([-1.,1.],(G,p)),goal=np.repeat(.7*rng.choice([-1.,1.],(N//8,h)),8,axis=0),
                ticks=np.r_[0,limits[1:7]+15,(limits[7:-1,None]+[0,7,31,192]).ravel(),N-1],
                pe=rng.normal(size=(4,32,p))*scale,px=rng.normal(0,.04,(4,32,p)),
                py=rng.normal(0,.04,(4,32,h)),pg=np.repeat(.7*rng.choice([-1.,1.],(4,4,h)),8,axis=1))
def path(s,p,c):return BASE/'runs'/f'{s}-{p}-{c}.npz'
def load(s,p,c):
    with np.load(path(s,p,c)) as f:return dict(f)

def batch(p,c,hide=False):
    records=[draw(s,p) for s in SEEDS]
    a={k:np.stack([r[k] for r in records]) for k in records[0]}
    if hide:a['ny'][:,C:]=np.nan;a['py'][:]=np.nan
    n=len(records);k=p//3
    z=a['init'][:,None].copy();previous=np.zeros_like(z)
    def obs(t):return z@a['sense']+a['nx'][:,None,t]
    def target(t):return z@a['panel']+a['ny'][:,None,t]
    def base(t):
        new=.99*z
        new[:,:,:k]=.9*z[:,:,:k] if c=='Drift' else 1.45*z[:,:,:k]-.72*previous[:,:,:k]
        return new+a['eps'][:,None,t]
    x=np.empty((n,G+1,p));y=np.empty((n,C,a['panel'].shape[2]))
    for t in range(G):
        x[:,t]=obs(t)[:,0]
        if t<C:y[:,t]=target(t)[:,0]
        previous,z=z,base(t)+a['u'][:,t:t+1]@a['maps'][:,0]
    x[:,G]=obs(G)[:,0]
    P,B,reader,f,initial,var,v,e=practice(x,y,a['u'])
    store=Library(initial,var,v,e)
    true=P[:,None].swapaxes(-1,-2)@a['maps']@a['sense'][:,None]@B[:,None].swapaxes(-1,-2)
    z=np.repeat(z,M,axis=1);previous=np.repeat(previous,M,axis=1)
    now=project(obs(G),B[:,None]);old=np.repeat(project(x[:,G-1],B)[:,None],M,axis=1)
    loss=np.empty((n,N,M,3));cmd=np.empty((n,N,M,p));selected=np.empty((n,N,3),np.int8)
    blocks=[];candidates=[];examples={};weights=[]
    idx=np.arange(n)
    for j in range(N):
        if j==T:
            probes=branches(c,a,store,P,B,reader,f,true,z,previous,old,now,obs(G+T))
        t=j+G;motor=a['maps'][idx,a['setting'][:,j]]
        if j%32==0:candidates.append(store.candidate.copy())
        response,w=store.choose(true[idx,a['setting'][:,j]])
        weights.append(w)
        selected[:,j]=store.slot
        baseline=np.concatenate((now,old),axis=2)@f[:,1:]+f[:,:1]
        u=command(baseline,response,P[:,None],reader[:,None],a['goal'][:,None,j])
        u[:,7]=0;cmd[:,j]=u
        v=u@P
        pred=(baseline+rows(v,response))@reader[:,1:]+reader[:,:1]
        pred[:,7]=0
        reading=obs(t)
        previous,z=z,base(t)+u@motor
        nxt=project(obs(t+1),B[:,None])
        outcome=target(t+1);goal=a['goal'][:,None,j]
        effort=(u*u).sum(2)/goal.shape[2]
        loss[:,j,:,0]=((outcome-goal)**2).mean(2)+.05*effort
        loss[:,j,:,1]=((pred-outcome)**2).mean(2)
        loss[:,j,:,2]=effort
        i,l=np.nonzero(a['ticks']==j)
        if len(i):
            for name,item in [('x',reading),('y',outcome),('pred',pred),('prob',store.prob)]:
                if name not in examples:examples[name]=np.empty((*a['ticks'].shape,*item.shape[1:]))
                examples[name][i,l]=item[i]
        admission=store.update(v,nxt-baseline)
        if admission is not None:blocks.append(admission)
        old,now=now,nxt
    arrays=dict(P=P,B=B,reader=reader,f=f,initial=initial,var=var,cmd=cmd,loss=loss,selected=selected,
                admitted=np.stack(blocks,1).astype(np.int8),candidate=np.stack(candidates,1),
                weights=np.stack(weights,1),limits=a['limits'],ticks=a['ticks'],**examples,**probes)
    for i,s in enumerate(SEEDS):
        yield dict(seed=s,p=p,c=c,**{k:v[i] for k,v in arrays.items()})

def branches(c,a,store,P,B,reader,f,true,z,previous,old,now,reading):
    n=len(z);p=z.shape[-1];k=p//3
    flatten=lambda x:np.repeat(x,8,axis=0)
    joint=lambda x:x[:,[4,5,6,7,9,10,11,12]].reshape((n*8,)+x.shape[2:])
    motor=joint(a['maps']);known=joint(true)
    sim=Test(*[flatten(x) for x in (store.first,store.w[:,0],store.prob[:,0],store.hv[:,0],store.he[:,0],true[:,:4],store.var[:,0,0])])
    P,B,reader,f=map(flatten,(P,B,reader,f))
    def start(x):return np.repeat(flatten(x[:,:1]),L,axis=1)
    z,previous,old,now,reading=map(start,(z,previous,old,now,reading))
    def get(name):return a[name][:,[0,1,2,3]*2].reshape(n*8,32,1,-1)
    eps,nx,ny,goals=map(get,('pe','px','py','pg'))
    out={}
    for t in range(32):
        r,coef=sim.choose(known)
        baseline=np.concatenate((now,old),axis=2)@f[:,1:]+f[:,:1]
        goal=goals[:,t]
        u=command(baseline,r,P[:,None],reader[:,None],goal)
        v=u@P
        pred=(baseline+rows(v,r))@reader[:,1:]+reader[:,:1];pred[:,-1]=0
        base=.99*z
        base[:,:,:k]=.9*z[:,:,:k] if c=='Drift' else 1.45*z[:,:,:k]-.72*previous[:,:,:k]
        previous,z=z,base+eps[:,t]+u@motor
        x=z@flatten(a['sense'])+nx[:,t]
        nxt=project(x,B[:,None])
        outcome=z@flatten(a['panel'])+ny[:,t]
        effort=(u*u).sum(2)/goal.shape[2]
        loss=np.stack([((outcome-goal)**2).mean(2)+.05*effort,((outcome-pred)**2).mean(2),effort],axis=2)
        for name,item in [('x',reading),('y',outcome),('pred',pred),('cmd',u),('loss',loss),('weights',coef),('prob',sim.prob)]:
            out.setdefault('probe_'+name,[]).append(item.reshape(n,2,4,*item.shape[1:]))
        sim.update(t,v,nxt-baseline)
        old,now,reading=now,nxt,x
    return {key:np.stack(values,3) for key,values in out.items()}
if __name__=='__main__':
    p,c=JOBS[int(sys.argv[1])]
    for r in batch(p,c):np.savez_compressed(path(r['seed'],p,c),**r)
    print(p,c,'saved',flush=True)
