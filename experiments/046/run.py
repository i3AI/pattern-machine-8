"""Three-dimensional sensor encoders with scalar, changing consumers."""
from pathlib import Path
import copy,sys,importlib.util
import numpy as np
from pm8.contact import fit
from pm8.evidence import Ridge
from pm8.referral import Trials,skip
from pm8.preview import sample,describe
from pm8.calibration import propose,issue

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('world45',BASE.parent/'045/run.py')
world=importlib.util.module_from_spec(spec)
spec.loader.exec_module(world)
SEEDS=range(84600,84620)
CASES=world.CASES
N=12
S,R,T=96,112,128
CONDITIONS=['Quiet','Sign','Mix','World','Both']
METHODS=['Direct','Recent','Sign','Own','Shared','Shuffle','Informed','Locked','Repair','Vector']
Q=[17,57]


def config(seed):
    r=np.random.default_rng([seed,46])
    layout=np.stack([r.permutation(N)+j*N for j in range(3)],1)
    mask=np.zeros(N,bool)
    mask[r.choice(N,2,replace=False)]=True
    mixing=np.tile(np.eye(3),(N,1,1))
    q,d=np.linalg.qr(r.normal(size=(2,3,3)))
    mixing[mask]=q*np.sign(np.diagonal(d,axis1=1,axis2=2))[:,None,:]
    own=np.repeat(np.arange(N),3)
    a=skip(r.integers(N-1,size=N*3),own[:,None])
    b=skip(r.integers(N-2,size=N*3),np.column_stack([own,a]))
    return dict(layout=layout,mask=mask,mixing=mixing,first=np.column_stack([a,b]),
                ranks=r.integers(N-3-np.arange(8),size=(T//2,N*3,8)),
                donor=np.stack([r.permutation(N) for _ in range(T)]))


def generate(seeds,case):
    cfg=[config(s) for s in seeds]
    layout=np.stack([a['layout'].ravel() for a in cfg])
    def get(change):
        x=world.physical(seeds,case,change)
        return np.take_along_axis(x,layout[None,:,:,None],axis=2).reshape(T,-1,3,128)
    raw=get(False)
    alt=get(True)
    np.testing.assert_array_equal(raw[:S],alt[:S])
    return cfg,raw,alt


def intervene(cfg,raw,alt,condition):
    n=raw.shape[1]
    identity=np.tile(np.eye(3),(n,1,1))
    mix=identity.copy()
    if condition in ('Mix','Both'):mix=np.vstack([a['mixing'] for a in cfg])
    if condition=='Sign':mix[np.concatenate([a['mask'] for a in cfg])]*=-1
    x=(alt if condition in ('World','Both') else raw).astype(float)
    x[S:R]=mix@x[S:R]
    return x,mix.swapaxes(1,2)


def vector_shift(g,order):
    ix=np.zeros((len(g),50),int)
    ix[:,:13]=np.arange(13)
    ix[:,13:37]=(13+12*order[:,:,None]+np.arange(12)).reshape(len(g),24)
    ix[:,-1]=49
    h=g[np.arange(len(g))[:,None,None],ix[:,:,None],ix[:,None,:]]
    h[:,37:49,:]=0
    h[:,:,37:49]=0
    return h


def vector(raw,addr,g):
    n=len(raw)
    t=np.lib.stride_tricks.sliding_window_view(raw,4,axis=2)[:,:,:121].transpose(0,2,1,3).reshape(n,121,12)
    y=raw[:,:,7:].reshape(-1,121)
    x=np.concatenate([np.ones((3*n,121,1)),np.repeat(t,3,axis=0),
                      t[addr//3].transpose(0,2,1,3).reshape(3*n,121,36)],2)
    pred=(x@fit(g)[...,None])[...,0].reshape(n,3,121)
    a=np.concatenate([x,y[...,None]],2)
    return pred,.8*g+a.swapaxes(1,2)@a


def collect(cfg,raw,inverse,state,b,e,mode):
    net,reader,matrix,gram=state
    n=len(matrix)
    i=np.arange(n*3)
    own=i//3%N
    base=i//(N*3)*(N*3)+i%3
    ranks=np.concatenate([a['ranks'] for a in cfg],1)
    donors=np.hstack([a['donor'] for a in cfg])+np.arange(n)//N*N
    lock=mode in ('Locked','Repair')
    rec={k:[] for k in ['links','loss','sample']}
    if mode in ('Shared','Sign','Own','Shuffle','Repair'):
        rec.update(matrix=[],evidence=[])
    if gram is not None:rec.update(vector_loss=[],vector_sample=[])
    for t in range(b,e):
        if not lock and t%2==0:
            if t:
                if gram is not None:
                    gram=vector_shift(gram,np.argsort(-net.score,axis=1,kind='stable')[:,:2])
                net.promote()
            opts=sample(own,net.peers[:,:2],ranks[t//2])
            if t:
                prev=raw[t-1,:,:,-32:].reshape(-1,32).astype(float)
                feat=describe(prev,prev[base[:,None]+3*opts])
                net.peers[:,2]=opts[i,feat[:,:,9:].max(2).argmax(1)]
            else:net.peers[:,2]=opts[:,0]
        addr=base[:,None]+3*net.peers
        v=raw[t].astype(float)
        weights=(*net.weights(net.priority),reader.issue())
        if mode=='Informed':matrix=inverse if S<=t<R else np.tile(np.eye(3),(n,1,1))
        post=matrix
        if 'matrix' in rec:
            post,ev=propose(v,addr,weights,matrix,mode,donors[t])
            rec['matrix'].append(post)
            rec['evidence'].append(ev.astype('f'))
        pred,res,d,x,z,y=issue(v,matrix,post,addr,weights)
        def save(p,prefix=''):
            err=((v[:,:,7:]-p)**2).sum(1)
            rec[prefix+'loss'].append(np.column_stack([err[:,:29].sum(1),err[:,29:].sum(1)]))
            rec[prefix+'sample'].append(p[:,:,Q])
        save(pred)
        if gram is not None:
            vp,gram=vector(v,addr,gram)
            save(vp,'vector_')
        rec['links'].append(net.peers.reshape(n,3,3).astype('u1'))
        if not lock:
            if mode=='Recent' and t>=79:
                net.private.fill(0)
                net.stats.fill(0)
                reader.stats.fill(0)
            reader.observe(d.swapaxes(1,2),res)
            # Only the residual is used for scoring the issued corrections.
            net.resolve(t,net.priority,x,z,y,y-res,d)
        matrix=post
    return (net,reader,matrix,gram),{k:np.stack(v) for k,v in rec.items()}


def run(seeds,case):
    cfg,raw,alt=generate(seeds,case)
    n=len(seeds)*N
    identity=np.tile(np.eye(3),(n,1,1))
    init=(Trials(np.vstack([a['first'] for a in cfg])),Ridge(3*n,3),identity,np.zeros((3*n,50,50)))
    warm,pre=collect(cfg,raw,identity,init,0,79,'Direct')
    data=dict(raw=raw,world=alt[S:])
    def store(prefix,rec):
        for k,v in rec.items():
            if k.startswith('vector_'):data[prefix.replace('Direct_','Vector_')+k[7:]]=v
            else:data[prefix+k]=v
    store('pre_Direct_',pre)
    recent,_=collect(cfg,raw,identity,(*copy.deepcopy(warm[:3]),None),79,80,'Recent')
    common,last=collect(cfg,raw,identity,warm,79,80,'Direct')
    store('last_Direct_',last)
    for mode in METHODS[:-1]:
        if mode in ('Locked','Repair'):
            state=anchor
        else:
            initial=recent if mode=='Recent' else common
            if mode!='Direct':initial=(*initial[:3],None)
            state,rec=collect(cfg,raw,identity,copy.deepcopy(initial),80,S,mode)
            if mode=='Direct':anchor=(*state[:3],None)
            store(mode+'_',rec)
        for condition in CONDITIONS:
            v,inv=intervene(cfg,raw,alt,condition)
            _,rec=collect(cfg,v,inv,copy.deepcopy(state),S,T,mode)
            store(condition+'_'+mode+'_',rec)
        print(case,seeds[0],mode,flush=True)
    for j,s in enumerate(seeds):
        yield dict(seed=s,case=case,**{k:v[:,j*N:(j+1)*N] for k,v in data.items()})


def name(seed,case):return BASE/'runs'/f'{seed}_{case}.npz'


def load(seed,case):
    with np.load(name(seed,case)) as z:return dict(z)


if __name__=='__main__':
    for case in ([sys.argv[1]] if len(sys.argv)>1 else CASES):
        for j in range(0,len(SEEDS),4):
            for a in run(SEEDS[j:j+4],case):
                np.savez_compressed(name(a['seed'],case),**a)
