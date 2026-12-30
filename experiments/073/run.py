from pathlib import Path
import sys
from pm8.retention import *

BASE=Path(__file__).resolve().parent
SEEDS=range(87300,87316)
N=6144
B=64
DOM=['Motion','Tone']
SIZES=(16,64)
NAMES=['Value','Count','Local','Recent','Late','Random','Given','Full','Dense','Zero','Old','Across']
# Selected record lists for the seven bounded policies plus the transplanted policy.
SLOT=[0,1,2,3,4,5,6,11]
def path(seed,n,d,b):
    return BASE/'runs'/f'{seed}-{n}-{d}-{b}.npz'

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def draw(s,n,d):
    r=np.random.default_rng([s,n,d,73])
    q,_=np.linalg.qr(np.random.default_rng([s,73]).normal(size=(2,2)))
    p=np.arange(N)
    direction=r.choice([-1,1])*np.cumprod(np.where(r.random(N)<.06,-1,1))
    theta=r.uniform(0,2*np.pi)+np.cumsum(1.35*direction+r.normal(0,.12,N))
    u=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    context=u+r.normal(0,.08,u.shape)
    a=unit(r.normal(size=(N,n,2)))
    tag=a@q+r.normal(0,.08,a.shape)
    dot=(a*u[:,None]).sum(2)
    signed=dot*np.where((p>=2048)&(p<4096),-1.,1.)[:,None]
    # Gumbel maximum implements sampling from the softmax.
    requested=(6*abs(dot)+r.gumbel(size=dot.shape)).argmax(-1)
    signal=signed[p,requested]>0
    key=unit(r.normal(size=(N,n,8)))
    request=unit(key[p,requested]+r.normal(0,.22,(N,8)))
    def make(m):
        phi=r.uniform(0,2*np.pi,(N,m,1))
        if not d:
            ang=phi+r.uniform(-1,1,(N,m,1))*np.arange(4)
            return np.sqrt(2)*np.stack([np.cos(ang),np.sin(ang)],axis=-1).reshape(N,m,8)
        return np.sqrt(2)*np.sin(phi+r.uniform(.5,3.5,(N,m,1))*np.arange(8)*np.pi/4)
    clean=make(n)
    content=clean+r.normal(0,.08,clean.shape)
    target=np.where(signal[:,None],clean[p,requested],make(1)[:,0])+r.normal(0,.08,(N,8))
    ties=r.random((N,n)).argsort(axis=1).argsort(axis=1)
    order=np.concatenate([r.permutation(ii) for ii in np.split(p,3)])
    return dict(context=context,tag=tag,key=key,content=content,request=request,target=target,
                ties=ties,signed=signed,requested=requested,signal=signal,order=order)

def reorder(a,b):
    idx=a['order'] if b else np.arange(N)
    return {k:v[idx] if b else v for k,v in a.items() if k!='order'}

def operate(a,donor=None):
    # The donor-only pass deliberately never accesses any field containing
    # target values, hidden request IDs, reliability or signed alignments.
    ctx=a['context'];lag=previous(ctx);h=np.column_stack((lag,previous(lag)))
    n=a['content'].shape[1];k=n//4
    slow=Moments(4,2);policy=Moments(5,5);reader=Moments(5,8);wide=Moments(1)
    log={}
    def save(**record):
        for name,x in record.items():log.setdefault(name,[]).append(x)
    last=np.zeros((1,2))
    for j in range(0,N,B):
        g=slice(j,j+B);t=np.arange(B)[:,None]
        cw=slow.issue()
        f=h[g]@cw.T
        x=a['content'][g];tag=a['tag'][g];ties=a['ties'][g]
        sim=(a['request'][g,None]*a['key'][g]).sum(2)
        feat=features(tag,f)
        if donor is not None:
            pw=donor['pw'][j//B,:1];rw=donor['rw'][j//B,:1]
            slots=retain((feat@pw.T).transpose(0,2,1),ties[:,None],k)
        else:
            pw=policy.issue();rw=reader.issue();dw=wide.issue()
            if j==2048:old=rw[0].copy()
            if not j:old=rw[0].copy()
            late=previous(f);late[:1]=last;last=f[-1:]
            phi=np.stack([feat,feat,feat,features(tag,lag[g]),features(tag,late)],axis=1)
            priority=np.einsum('bmni,mi->bmn',phi,pw)
            slots=retain(np.concatenate([priority,np.zeros((B,1,n))],axis=1),ties[:,None],k)
            informed=np.argsort(a['signed'][g],axis=-1)[:,None,-k:]
            slots=np.concatenate([slots,informed],axis=1)
        win=lookup(sim,slots)
        if donor is None:
            full=np.where(sim.max(1)>=.65,sim.argmax(1),-1)
            win=np.column_stack([win,full])
        rows=x[t,win]*(win>=0)[...,None]
        inputs=feat[t,win]
        gain=(inputs*rw).sum(2)
        slow.learn(np.broadcast_to(h[g],(2,B,4)),ctx[g].T)
        if donor is not None:
            save(slots=slots[:,0],win=win[:,0],gain=gain[:,0])
            continue
        target=a['target'][g]
        dense=np.einsum('bi,bij->bj',sim,x)
        oldgain=inputs[:,0]@old
        save(slots=slots,win=win,gain=gain,old=oldgain,forecast=f,
             cw=cw[None],pw=pw[None],rw=rw[None],dw=dw.reshape(1))
        # Learning is simultaneous, and uses only the outcomes of this block.
        low=slots[:,:5]
        present=low==win[:,:5,None]
        benefit=(2*rows[:,:5]*target[:,None]-rows[:,:5]**2).mean(-1)
        ret=present*benefit[...,None]
        ret[:,1]=present[:,1]
        own=x[t,low[:,2]]
        if j+B<N:
            future=a['content'][j+1:j+B+1,0]
            ret[:,2]=(2*own*future[:,None]-own**2).mean(-1)
            z=np.take_along_axis(phi,low[...,None],axis=2)
            policy.learn(z.transpose(1,0,2,3).reshape(5,-1,5),ret.transpose(1,0,2).reshape(5,-1))
        # At the last boundary no storage weights will be issued again.
        designs=(inputs[:,:,None,:]*rows[:,:,:,None]).transpose(1,0,2,3).reshape(8,-1,5)
        reader.learn(designs/np.sqrt(8),np.broadcast_to(target.ravel(),(8,B*8))/np.sqrt(8))
        wide.learn(dense.reshape(1,-1,1)/np.sqrt(8),target.reshape(1,-1)/np.sqrt(8))
    return {key:np.concatenate(v) for key,v in log.items()}

def pack(r,copy,n):
    sel=np.concatenate([r.pop('slots'),copy['slots'][:,None]],axis=1)
    bits=np.zeros((N,8,n),np.uint8)
    np.put_along_axis(bits,sel,1,axis=2)
    return {**r,'keep':np.packbits(bits,axis=2),'win':np.column_stack([r['win'],copy['win']]).astype(np.int8),
            'gain':np.column_stack([r['gain'],copy['gain']])}

def job(s,n):
    base=[draw(s,n,d) for d in range(2)]
    for b in range(2):
        worlds=[reorder(a,b) for a in base]
        raw=[operate(a) for a in worlds]
        copies=[operate({k:a[k] for k in ['context','tag','ties','content','key','request']},raw[1-d]) for d,a in enumerate(worlds)]
        for d in range(2):np.savez_compressed(path(s,n,d,b),**pack(raw[d],copies[d],n))
    print(s,n,flush=True)
if __name__=='__main__':
    i=int(sys.argv[1]);job(SEEDS[i%16],SIZES[i//16])
