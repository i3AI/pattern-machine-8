from pathlib import Path
import json,numpy as np,sys
from pm8.assignment import M,NAMES,live,digest
BASE=Path(__file__).resolve().parent
SEEDS=np.arange(89000,89012);B=512;T=16
def job(i):return (4,12)[i//2],i%2==0
def path(i):return BASE/'runs'/f'{i}.npz'
def read(i):
    with np.load(path(i)) as f:return dict(f)
def generate(seed,n):
    rng=np.random.default_rng([90,seed])
    with np.load(BASE.parent/'089'/'source.npz') as f:
        seq=[2.*np.unpackbits(f['text'][:,:,None],axis=2)-1,f['ink']/127.5-1]
    ids=np.stack([rng.permutation(12) for _ in range(2)],1).flatten()[:12]
    frames=[];meta=[]
    for j in range(12):
        pos=rng.integers(8193)
        perm=rng.permutation(8)
        a=seq[j%2][ids[j],pos:pos+8192][:,perm]
        frames.append(a*rng.choice([-1,1],size=(8192,1)))
        meta.append([ids[j],pos,*perm])
    y=np.stack(frames[:n],1).reshape(B,T,n,8).transpose(0,2,1,3)
    arrays=[rng.random((B,12,T))<.25,rng.integers(6,size=(B,12,T),dtype='b'),
            rng.integers(4,size=(B,12,4),dtype='b')+4*np.arange(4,dtype='b'),rng.integers(2,size=(B,12,T),dtype='b')]
    rng=np.random.default_rng([90,seed,n])
    groups=np.stack([rng.permutation(np.arange(a,n,2)).reshape(-1,2) for a in [0,1]],axis=1).reshape(-1,4)
    group=np.argsort(groups.ravel())//4;lag=np.argsort(groups.ravel())%2
    def modes(p):
        start=rng.integers(2,size=(1,p))
        flip=rng.random((B,p))<1/16
        states=np.cumsum(np.vstack([start,flip]),0)%2
        return states[np.arange(1,B+1)[:,None]-lag,group if p<n else np.arange(n)]
    linked=modes(n//4);ind=modes(n)
    shock=rng.random((B,n))<1/48
    active=np.logical_or.reduce([np.pad(shock,((a,0),(0,0)))[:B] for a in range(4)])
    return dict(y=y,group=group,lag=lag,shock=shock,active=active,linked=linked,ind=ind,
                meta=np.array(meta[:n]),**dict(zip(['explore','draw','teach','label'],[a[:,:n] for a in arrays])))
def world(i):
    n,linked=job(i)
    rows=[generate(s,n) for s in SEEDS]
    r={key:np.stack([z[key] for z in rows]) for key in rows[0]}
    mode=r['linked' if linked else 'ind']^r['active']
    r['mode']=mode.astype('b')
    r['y'][...,6:]*=(1.-2*mode)[...,None,None]
    return r
def execute(r):
    n=r['y'].shape[2];t=np.arange(T);s=np.arange(n)
    def sample(b,k,j):
        a=k[:,None,None]
        value=r['y'][a,b,s[:,None],t,j]
        i=r['teach'][k,b]
        h=r['label'][a,b,s[:,None],i]
        return value,i,h,r['y'][a,b,s[:,None],i,6+h]
    return live(n,B,r['explore'],r['draw'],r['mode'],sample)
def run(i):
    r=world(i);out=execute(r)
    assert all(np.isfinite(v).all() for k,v in out.items() if k!='trace')
    np.savez_compressed(path(i),**out,input=np.array([digest(*r.values())],dtype='V32'),
                        **{k:v for k,v in r.items() if k!='y'})
    print(i,job(i),out['prediction'].shape,path(i).stat().st_size)
if __name__=='__main__':run(int(sys.argv[1]))
