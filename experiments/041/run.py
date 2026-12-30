from pathlib import Path
import importlib.util
import numpy as np
from pm8.contact import Receivers,predict
from pm8.evidence import features,Ridge

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("peers040",BASE.parent/'040'/'run.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
mapping,inputs=prev.mapping,prev.inputs
SEEDS=range(84100,84120)
CASES=['Springs','Traffic']
ORDERS=['Ordered','Shuffle']
METHODS=['Overlap','Rank','Sum','First','Mean','Pair','Direct','Local',
         'Old overlap','Old rank','Across overlap','Across rank']
PROBES=['Real','Silence','Echo']
T,H=128,121


def records():
    items=[]
    for case in CASES:
        for seed,a in zip(SEEDS,prev.source.physical(SEEDS,case)):
            r=np.random.default_rng([seed,41])
            perm=r.permutation(12)
            priority=np.stack([r.permutation(np.delete(np.arange(12),j)) for j in range(12)])
            order=np.concatenate([r.permutation(4096)+b*4096 for b in range(4)])
            items.append(dict(a,seed=seed,case=case,perm=perm,priority=priority,order=order))
    return items


def run(items):
    n=len(items)*2
    m=n*12
    data=np.concatenate([inputs(a) for a in items])
    priority=np.repeat(np.stack([a['priority'] for a in items]),2,0).reshape(-1,11)
    batch=np.repeat(np.arange(n),12)
    net=Receivers(priority)
    readers=[Ridge(m,j) for j in (6,3,53)]
    out={k:[] for k in ('links','coeff','weights','direct')}
    for t in range(T):
        d=data[:,t]
        w=np.lib.stride_tricks.sliding_window_view(d,4,axis=1)[:,:H].transpose(0,2,1,3)
        x=np.concatenate((np.ones((m,H,1)),w.reshape(-1,H,4)),axis=2)
        c=net.choose()
        other=w[batch[:,None],c]
        co=net.weights(c)
        local,change=predict(x,other,*co)
        f=features(change.swapaxes(1,2))
        full=np.zeros((m,12,H,4))
        full[net.row,c]=other
        joint=np.concatenate((x,full.transpose(0,2,1,3).reshape(m,H,48)),axis=2)
        o,r,j=[unit.issue() for unit in readers]
        out['links'].append(c.astype('b'))
        out['coeff'].append(np.column_stack((co[0],co[1].reshape(m,27))))
        out['weights'].append(np.column_stack((o,r)))
        out['direct'].append(j)
        y=d[:,7:].transpose(0,2,1).reshape(m,H)
        readers[0].observe(f,y-local)
        readers[1].observe(f[:,:,:3],y-local)
        readers[2].observe(joint,y)
        net.resolve(t,c,x,other,y,local,change)
    results={k:np.stack(v,1).reshape(len(items),2,12,T,-1) for k,v in out.items()}
    return [{k:v[i] for k,v in results.items()} for i in range(len(items))]


def load(seed,case):
    with np.load(BASE/'runs'/f'{seed}_{case}.npz') as z:return dict(z)


def components(a,k):
    data=inputs(a)[k].transpose(2,0,1)
    win=np.lib.stride_tricks.sliding_window_view(data,4,axis=-1)[...,:H,:]
    x=np.concatenate((np.ones((*win.shape[:-1],1)),win),axis=-1)
    p=a['links'][k]
    peer=win[p,np.arange(T)[None,:,None]]
    w=a['coeff'][k]
    local=np.einsum('...ij,...j->...i',x,w[...,:5])
    def apply(weights,extra):
        return np.einsum('...ij,...kj->...ik',x,weights)+np.einsum('...kij,...kj->...ik',peer,extra)
    h=w[...,5:].reshape(12,T,3,9)
    d=apply(h[...,:5],h[...,5:])
    j=a['direct'][k]
    direct=np.einsum('...ij,...j->...i',x,j[...,:5])+np.einsum('...kij,...kj->...i',peer,
        j[...,5:].reshape(12,T,12,4)[np.arange(12)[:,None,None],np.arange(T)[None,:,None],p])
    return data[...,7:],local,d,direct


def forecasts(parts,w,foreign,probe=0):
    _,l,d,j=parts
    if probe:
        d=d.copy()
        d[...,1]=0 if probe==1 else .9*d[...,0]+.1*d[...,1]
    f=features(d)
    def pair(weights):
        return [l+(f@weights[...,:6,None])[...,0],l+(d@weights[...,6:,None])[...,0]]
    return np.stack([*pair(w),l+d.sum(-1),l+d[...,0],l+d.mean(-1),l+d[...,:2].sum(-1),j,l,
                     *pair(w[:,32:33]),*pair(foreign[:,32:33])],axis=-1)


def masks(a,k):
    p=a['links'][k]
    novel=np.zeros((12,128),bool)
    newpair=np.zeros_like(novel)
    neighbors=np.zeros_like(novel)
    for u in range(12):
        visited=set()
        groups=set()
        pairs=set()
        for t,c in enumerate(p[u]):
            triple=frozenset(c)
            pair=frozenset(c[:2])
            novel[u,t]=triple.issubset(visited) and triple not in groups
            newpair[u,t]=pair not in pairs
            visited.update(c)
            groups.add(triple)
            pairs.add(pair)
            pos=mapping(a,t)
            neighbors[u,t]=set((pos[c[:2]]-pos[u])%12)=={1,11}
    return novel,newpair,neighbors


if __name__=='__main__':
    items=records()
    for i in range(0,len(items),5):
        chunk=items[i:i+5]
        for a,b in zip(chunk,run(chunk)):
            np.savez_compressed(BASE/'runs'/f"{a['seed']}_{a['case']}.npz",**a,**b)
            print(a['seed'],a['case'],flush=True)
