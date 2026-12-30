from pathlib import Path
import sys,hashlib
from pm8.consequence import *

BASE=Path(__file__).resolve().parent
SEEDS=range(87400,87416);N=3072;B=64;P=18
SIZES=(16,64);DOM=['Motion','Tone']
NAMES=['Round','Forward','Gram','Raw','Commands','Late','Random','Count','Full','Known','Broken','Fresh','First','Old']
def path(s,n,d):return BASE/'runs'/f'{s}-{n}-{d}.npz'
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def pair(r,shape):
    v=r.normal(size=(*shape,2,6))
    a=unit(v[...,0,:]);b=v[...,1,:]
    return np.stack([a,unit(b-(a*b).sum(-1,keepdims=True)*a)],-2)
def draw(s,n,d):
    r=np.random.default_rng([s,n,d,74])
    q,_=np.linalg.qr(np.random.default_rng([s,74]).normal(size=(2,2)))
    i=np.arange(N)
    direction=r.choice([-1,1])*np.cumprod(np.where(r.random(N)<.06,-1,1))
    theta=r.uniform(0,2*np.pi)+np.cumsum(1.35*direction+r.normal(0,.12,N))
    u=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    context=u+r.normal(0,.08,u.shape)
    a=unit(r.normal(size=(N,n,2)))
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
    commands=unit(r.normal(size=(N,8,8)))
    return dict(context=context,tag=tag,x=x,y=y,ties=ties,commands=commands,requested=requested,signal=signal)

def contacts(s,n,d,b,who,angle=None):
    r=np.random.default_rng([s,n,d,74,1,b])
    row=np.arange(B)
    motor=pair(r,(B,n))
    sensor=pair(r,(B,n))*np.array([[1.6],[.55]])
    changed=N//3<=b*B<2*N//3
    test=pair(r,(B,))*np.array([[1.6],[.55]]) if changed else sensor[row,who]
    substitute=pair(r,(B,))
    u=r.normal(size=(B,n+1,P,6))
    noise=r.normal(0,.12,size=u.shape)
    def response(uu,mm,ss,sat):
        z=uu@transpose(mm)
        return (1.5*np.tanh(z) if sat else z)@ss
    seen=response(u[:,:n],motor,sensor,d)
    q=response(u[:,-1],motor[row,who],test,bool(d)^changed)
    other=response(u[:,-1],substitute,test,not d) if changed else q
    if angle is not None:
        c=np.cos(angle);v=np.sin(angle)
        rotation=np.stack([c,-v,v,c],1).reshape(B,2,2)
        other=response(u[:,-1],motor[row,who],rotation@test,not d)
    return u,np.concatenate([seen,q[:,None]],axis=1)+noise,other+noise[:,-1]

def simulate(s,n,d):
    a=draw(s,n,d)
    log={};k=n//4
    lag=previous(a['context']);h=np.column_stack((lag,previous(lag)))
    slow=Moments(4,2);policy=Moments(5,11);reader=Moments(5,11);fresh=Moments(8)
    old=np.zeros(5);row=np.arange(B);t=row[:,None]
    for b in range(N//B):
        j=b*B;g=slice(j,j+B)
        ids=a['requested'][g];tag=a['tag'][g];x=a['x'][g]
        u,y,other=contacts(s,n,d,b,ids)
        sim=compare(u,y,other)
        cw=slow.issue();pw=policy.issue();rw=reader.issue();fw=fresh.issue()[0]
        if j==1024:old=rw[0].copy()
        f=h[g]@cw.T
        feat=features(tag,f)
        score=(feat@pw.T).transpose(0,2,1)
        score[:,6]=0
        slots=retain(score,a['ties'][g,None],k)
        keep=np.zeros((B,11,n),dtype=np.uint8)
        np.put_along_axis(keep,slots,1,axis=-1);keep[:,8]=1
        win=lookup(sim[:,[0,1,2,3,4,5,0,0,0,0,6]].reshape(-1,n),slots.reshape(-1,1,k)).reshape(B,11)
        win[:,8]=np.where(sim[:,0].max(1)>=.65,sim[:,0].argmax(1),-1)
        win[:,9]=np.where(keep[row,9,ids],ids,-1)
        value=x[t,win]*(win>=0)[...,None]
        feat_at=feat[t,win]
        gain=(feat_at*rw).sum(-1)
        basis=np.zeros((B,14,8))
        basis[:,:11]=value*gain[...,None]
        basis[:,11]=fw
        basis[:,13]=value[:,0]*(feat_at[:,0]@old)[:,None]
        cmd=a['commands'][g]
        choice,pred=choose(basis,cmd)
        actual=cmd[t,choice]
        # Environment delivers one scalar for each executed command.
        reward=(actual*a['y'][g,None]).sum(2)
        read=(actual[:,:11]*value).sum(2)
        credit=teach(read,reward[:,:11],win,slots)
        stored=np.take_along_axis(feat[:,None],slots[...,None],axis=2)
        slow.learn(np.broadcast_to(h[g],(2,B,4)),a['context'][g].T)
        policy.learn(stored.transpose(1,0,2,3).reshape(11,-1,5),credit.transpose(1,0,2).reshape(11,-1))
        reader.learn((feat_at*read[...,None]).transpose(1,0,2),reward[:,:11].T)
        fresh.learn(actual[None,:,11],reward[None,:,11])
        digest=np.frombuffer(hashlib.sha256(sim.tobytes()).digest(),np.uint8)
        for key,item in dict(choice=choice.astype(np.int8),pred=pred,reward=reward,win=win.astype(np.int8),
                             keep=np.packbits(keep,axis=2),cw=cw,pw=pw,rw=rw,fw=fw,forecast=f,digest=digest,
                             effort=(u**2).sum((1,2,3)),sim=sim.astype(np.float32)).items():
            log.setdefault(key,[]).append(item)
    return {k:np.stack(v) if k in ('cw','pw','rw','fw','digest') else np.concatenate(v) for k,v in log.items()}
def read(s,n,d):
    with np.load(path(s,n,d)) as z:r=dict(z)
    r['keep']=np.unpackbits(r['keep'],axis=-1).astype(bool)
    return r
def job(i):return SEEDS[i%16],SIZES[i//32],i//16%2
if __name__=='__main__':
    par=job(int(sys.argv[1]));np.savez_compressed(path(*par),**simulate(*par));print(*par,flush=True)
