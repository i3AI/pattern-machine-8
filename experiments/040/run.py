from pathlib import Path
import importlib.util
import numpy as np
from pm8.contact import Receivers,predict

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("raw039",BASE.parent/'039'/'run.py')
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
SEEDS=range(84000,84020)
CASES=['Springs','Traffic']
METHODS=['Learn','Fixed','Geometry','Lock','Old','Dense','Local','Copy']
ORDERS=['Ordered','Shuffle']
N=16384
B=4096
T=128
H=121


def records():
    items=[]
    for case in CASES:
        for seed,a in zip(SEEDS,source.physical(SEEDS,case)):
            r=np.random.default_rng([seed,40])
            perm=r.permutation(12)
            priority=np.stack([r.permutation(np.delete(np.arange(12),j)) for j in range(12)])
            order=np.concatenate([r.permutation(B)+b*B for b in range(4)])
            items.append(dict(a,seed=seed,case=case,perm=perm,priority=priority,order=order))
    return items


def mapping(a,t):
    p=a['perm'].copy()
    if 32<=t<96:
        p[(p==0)|(p==6)]=6-p[(p==0)|(p==6)]
    return p


def inputs(a):
    raw=a['raw']
    y=np.stack([raw,raw[a['order']]]).reshape(2,T,T,12)
    return np.stack([y[:,t][:,:,mapping(a,t)] for t in range(T)],1)


def run(items):
    n=len(items)*2
    data=np.concatenate([inputs(a) for a in items])
    priority=np.repeat(np.stack([a['priority'] for a in items]),2,0).reshape(-1,11)
    batch=np.repeat(np.arange(n),12)
    row=np.arange(n*12)[:,None]
    net=[Receivers(priority) for _ in range(3)]
    net[1].fixed=priority[:,:3]
    dense=np.zeros((n,61,61))
    out={k:[] for k in ('pred','links','score','coeff')}
    for t in range(T):
        d=data[:,t]
        w=np.lib.stride_tricks.sliding_window_view(d,4,axis=1)[:,:H].transpose(0,2,1,3)
        x=np.concatenate((np.ones((n*12,H,1)),w.reshape(-1,H,4)),axis=2)
        y=d[:,7:].transpose(0,2,1).reshape(-1,H)
        perm=np.repeat(np.stack([mapping(a,t) for a in items]),2,0)
        inv=np.argsort(perm,axis=1)
        adj=inv[batch[:,None],(perm.reshape(-1,1)+np.array([-1,1]))%12]
        extra=((priority!=adj[:,:1])&(priority!=adj[:,1:])).argmax(1)
        net[2].fixed=np.column_stack((adj,priority[row,extra[:,None]]))
        if t==32:
            from copy import deepcopy
            net.append(deepcopy(net[0]))
            net[3].fixed=net[0].choose().copy()
            old=net[0].weights(net[3].fixed)
        estimates=[]
        contacts=[]
        out['score'].append(net[0].score.copy())
        for j,unit in enumerate(net):
            c=unit.choose()
            contacts.append(c)
            other=w[batch[:,None],c]
            co=unit.weights(c)
            base,change=predict(x,other,*co)
            estimates.append(base+change.sum(1))
            if j==0:
                out['coeff'].append(np.column_stack((co[0],co[1].reshape(-1,27))))
            unit.resolve(t,c,x,other,y,base,change)
        if t<32:
            estimates.extend([estimates[0]]*2)
            contacts.append(contacts[0])
        else:
            b,q=predict(x,other,*old)
            estimates.append(b+q.sum(1))
        full=np.concatenate((np.ones((n,H,1)),w.transpose(0,2,1,3).reshape(n,H,48)),axis=2)
        weights=np.linalg.solve(dense[:,:49,:49]+np.eye(49),dense[:,:49,49:])
        estimates.extend([(full@weights).transpose(0,2,1).reshape(-1,H),base,x[:,:,-1]])
        obs=np.concatenate([full,d[:,7:]],axis=2)
        dense=.8*dense+obs.transpose(0,2,1)@obs
        out['pred'].append(np.stack(estimates,axis=1).astype('f'))
        out['links'].append(np.stack(contacts,axis=1).astype('b'))
    results={k:np.stack(v,1).reshape(len(items),2,12,T,*v[0].shape[1:]) for k,v in out.items()}
    return [{k:v[i] for k,v in results.items()} for i in range(len(items))]


def load(seed,case):
    with np.load(BASE/'runs'/f'{seed}_{case}.npz') as z:return dict(z)


if __name__=='__main__':
    items=records()
    for i in range(0,len(items),5):
        chunk=items[i:i+5]
        for a,b in zip(chunk,run(chunk)):
            np.savez_compressed(BASE/'runs'/f"{a['seed']}_{a['case']}.npz",**a,**b)
            print(a['seed'],a['case'],flush=True)
