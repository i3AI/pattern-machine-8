from pathlib import Path
import importlib.util,sys
import numpy as np
from pm8.multirate import population,correct,hold
from pm8.intervention import Candidate
from pm8.evidence import Ridge
from pm8.referral import skip

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('w52',BASE.parent/'052/run.py')
world=importlib.util.module_from_spec(spec)
spec.loader.exec_module(world)
SEEDS=range(85300,85320)
CASES=['Store','Queue']
METHODS=['Slow','Immediate','Fixed','Reverse','Direct','Random','Idle']
D=3072
T=8*D
A=np.vstack([np.zeros(4),np.eye(4),-np.eye(4)])
P=len(METHODS)


def config(s,c):
    r=np.random.default_rng([s,53,CASES.index(c)])
    a,b=r.permutation(4)[:2]
    mid=np.arange(D)//1024==1
    worldname=['Motion','Bursts'][CASES.index(c)]
    external=np.concatenate([world.world(s+10000*j,worldname,12)[0][:7,:-1] for j in range(3)],axis=1)[:,:T+1]
    return dict(line=np.where(mid,b,a),polarity=r.choice([-1,1])*np.where(mid,-1,1),
                goal=r.choice([-.7,.7],D),reserve=r.random(D)<.25,
                order=r.random((D,9)).argsort(axis=1),external=external,
                noise=r.normal(0,.13,(D,8)) if c=='Store' else r.random((D,8)))


def draw(s,c,l):
    r=np.random.default_rng([s,53,CASES.index(c),l])
    a=skip(r.integers(11,size=12),np.arange(12)[:,None])
    b=skip(r.integers(10,size=12),np.column_stack([np.arange(12),a]))
    return np.column_stack([a,b]),r.integers(9,size=(12,(D if l else T)//64))


def evolve(x,d,noise,u,c):
    path=[]
    v=x[:,None] if c=='Store' else np.rint(6*x[:,None]+6)
    for t in range(8):
        act=u if t>=3 else np.zeros_like(u)
        if c=='Store':v=.84*v+.3*act+.1*d[:,t,None]+noise[:,t,None]
        else:
            prob=np.clip(.5-.045*(v-6)+.08*d[:,t,None]+.32*act,0,1)
            v=np.clip(v+np.where(noise[:,t,None]<prob,1,-1),0,12)
        path.append(v if c=='Store' else (v-6)/6)
    return np.stack(path,2)


def run(seeds,c):
    cfg=[config(s,c) for s in seeds]
    def expand(k):return np.repeat(np.stack([a[k] for a in cfg]),P,axis=0)
    goal,reserve,order,line,polarity,noise,ext=map(expand,['goal','reserve','order','line','polarity','noise','external'])
    m=len(seeds)*P
    i=np.arange(m)
    def learner(l):
        a,b=zip(*(draw(s,c,l) for s in seeds))
        copies=lambda v:np.repeat(np.stack(v)[:,0],P,axis=0)
        return Candidate(copies(a),copies(b),(i%P==2)&bool(l))
    fast,slow=learner(0),learner(1)
    direct=Ridge(m,9)
    df=np.zeros((m,32,9))
    dy=np.zeros((m,32))
    recent=np.zeros((m,12,4))
    recent[:,1:8,-1]=ext[:,:,0]
    coarse=np.zeros_like(recent)
    out={}
    def save(k,v):out.setdefault(k,[]).append(v.copy().reshape(len(seeds),P,*v.shape[1:]))
    for j in range(D):
        sf=slow.query(j,coarse,A)
        ff=fast.query(8*j,recent,A)
        if not j%32:w=direct.issue()
        u=np.column_stack([np.ones(m),coarse[:,0]])
        preds=sf.copy()
        preds[1::P]=ff[1::P]
        preds[4::P]=((u*w[:,:5]).sum(1)[:,None]+w[:,5:]@A.T)[4::P]
        preds[5::P]=0
        preds[6::P]=0
        errors=(preds-goal[:,j,None])**2
        perm=order[:,j]
        pick=perm[i,np.take_along_axis(errors,perm,1).argmin(1)]
        reverse=(i%P==3)&(pick>0)
        pick[reverse]=(pick[reverse]-1+4)%8+1
        chosen=np.where(reserve[:,j]|(i%P==5),perm[:,0],pick)
        chosen[6::P]=0
        act=A[chosen]
        eff=A[:,line[:,j]].T*polarity[:,j,None]
        readings=ext[:,:,8*j:8*j+9]
        paths=evolve(recent[:,0,3],np.clip(readings[:,0,:8],-1,1),noise[:,j],eff,c)
        target=paths[i,chosen]
        avg=target.mean(1)
        save('pred',preds)
        save('choice',chosen.astype('u1'))
        save('outcomes',paths.mean(2))
        save('trace',target)
        save('slowlinks',slow.net.peers.astype('u1'))
        save('fastlinks',fast.net.peers.astype('u1'))
        coarse[:,8:,-1]=act
        slow.record(j,coarse[:,None],avg[:,None])
        df[:,j%32]=np.column_stack([u,act])
        dy[:,j%32]=avg
        if j%32==31:direct.observe(df,dy)
        coarse=np.roll(coarse,-1,axis=2)
        coarse[:,0,-1]=avg
        coarse[:,1:8,-1]=readings[:,:,1:].mean(2)
        recent[:,8:,-1]=act
        future=np.concatenate([target[:,None],readings[:,:,1:],np.repeat(act[:,:,None],8,axis=2)],1)
        seq=np.concatenate([recent,future],2)
        fast.record(j*8,np.lib.stride_tricks.sliding_window_view(seq,4,axis=2)[:,:,:8].swapaxes(1,2),target)
        recent=seq[:,:,-4:].copy()
    data={k:np.stack(v,1) for k,v in out.items()}
    for j,s in enumerate(seeds):
        yield dict(seed=s,**cfg[j],**{k:v[j] for k,v in data.items()})


def streams(a,path=0):
    x=np.zeros((12,T+1))
    x[0,1:]=a['trace'][:,path].ravel()
    x[1:8]=a['external']
    motor=A[a['choice'][:,path]].T
    x[8:,:T]=np.repeat(motor,8,axis=1)
    slow=np.zeros((12,D+1))
    slow[:8,1:]=x[:8,1:].reshape(8,D,8).mean(2)
    slow[8:,:D]=motor
    return x,slow


def ordinary(a,c):
    x,coarse=streams(a)
    s=int(a['seed'])
    f,p,links,_=population(x,12,draw(s,c,0))
    sf,_,upper,_=population(coarse,12,draw(s,c,1))
    np.testing.assert_array_equal(np.repeat(links[0],4,axis=0),a['fastlinks'][:,0])
    np.testing.assert_array_equal(np.repeat(upper[0],32,axis=0),a['slowlinks'][:,0])
    np.testing.assert_allclose(sf[0],a['pred'][np.arange(D),0,a['choice'][:,0]],atol=1e-10)
    msg=np.repeat(sf[:8],8,1)
    delta=correct(x[:8],f[:8],[msg[:,:,None]])[:,:,0]
    forecast=np.stack([p[:8],f[:8],f[:8]+delta],2)
    cost=np.square(forecast-x[:8,1:,None]).reshape(8,D,8,3).sum(2)
    return dict(fast=links,upper=upper,feedback=sf[:8],cost=cost,sample=forecast[:,::8])


def name(s,c):return BASE/'runs'/f'{s}-{c}.npz'


def load(s,c):
    with np.load(name(s,c)) as z:return dict(z)


if __name__=='__main__':
    for c in CASES:
        for a in run(SEEDS,c):
            np.savez_compressed(name(a['seed'],c),**a,**ordinary(a,c))
            print(c,a['seed'],flush=True)
