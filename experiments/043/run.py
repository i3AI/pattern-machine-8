"""Run complete populations with matched physical streams and synchronous learning."""
from pathlib import Path
import importlib.util
import numpy as np
from pm8.contact import Receivers,predict
from pm8.referral import Trials,skip
from pm8.evidence import Ridge

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('world42',BASE.parent/'042/run.py')
world=importlib.util.module_from_spec(spec)
spec.loader.exec_module(world)
SEEDS=range(84300,84320)
CASES=world.CASES
SIZES=[12,72]
METHODS=['Draw','Ask','Shuffle','Group','Full']
T=160
Q=57
H=121


def settings(seed,n):
    r=np.random.default_rng([seed,43,n])
    home=r.permutation(n)
    shift=(12*np.arange(n//12)[:,None]+np.stack([r.permutation(12) for _ in range(n//12)])).ravel()
    mapping=np.tile(home,(T,1))
    mapping[96:128]=shift[home]
    order=np.argsort(home).reshape(-1,12)
    # Group receives a member list in opaque address order, without site information.
    members=np.sort(order,axis=1)[home//12]
    u=r.random((T//2+2,n))
    shuffle=np.stack([r.permutation(n) for _ in range(T//2)])
    priority=np.stack([r.permutation(n-1) for _ in range(n)])
    return dict(mapping=mapping,members=members,u=u,shuffle=shuffle,priority=priority)


def population(seeds,n,physical):
    data=[settings(s,n) for s in seeds]
    m=len(seeds)*n
    i=np.arange(m)
    own=i%n
    start=i-own
    mapping=np.concatenate([a['mapping'] for a in data],axis=1)
    raw=physical[np.arange(len(seeds))[:,None,None],np.arange(T)[None,:,None],
                 mapping.reshape(T,-1,n).transpose(1,0,2)].transpose(1,0,2,3).reshape(T,m,128)
    members=np.vstack([a['members'] for a in data])
    u=np.hstack([a['u'] for a in data])
    perm=np.hstack([a['shuffle'] for a in data])
    priority=np.vstack([a['priority'] for a in data])
    rec=dict(mapping=mapping.astype('u1'),raw=raw)
    for kind,method in enumerate(METHODS):
        full=method=='Full'
        group=method=='Group'
        if full:
            net=Receivers(priority,slots=n-1)
        else:
            width=12 if group else n
            rank=(u*(width-np.minimum(np.arange(len(u))[:,None]+1,3))).astype(int)
            me=(members==own[:,None]).argmax(1) if group else own
            a=skip(rank[0],me[:,None])
            b=skip(rank[1],np.column_stack([me,a]))
            first=np.column_stack([a,b])
            net=Trials(members[i[:,None],first] if group else first)
        reader=Ridge(m,3)
        out={k:[] for k in ['links','accept','gain','loss','sample','private','local']}
        for t in range(T):
            accepted=np.zeros(m,bool)
            if full:
                c=net.choose()
                addr=c+(c>=own[:,None])
            else:
                if t%2==0:
                    if t:net.promote()
                    source=None
                    if t%4==2 and method in ('Ask','Shuffle'):
                        source=net.peers[:,0]
                        if method=='Shuffle':source=perm[t//2,source+start]
                        source=source+start
                    if group:
                        banned=np.column_stack([own,net.peers[:,:2]])
                        loc=(members[:,:,None]==banned[:,None]).argmax(1)
                        net.peers[:,2]=members[i,skip(rank[t//2+2],loc)]
                    else:
                        accepted=net.propose(own,rank[t//2+2],np.zeros(m,int),source)
                c=net.priority
                addr=net.peers
            data_t=raw[t].astype(float)
            windows=np.lib.stride_tricks.sliding_window_view(data_t,4,axis=1)[:,:H]
            x=np.concatenate([np.ones((m,H,1)),windows],axis=2)
            z=windows[start[:,None]+addr]
            y=data_t[:,7:]
            private,change=predict(x,z,*net.weights(c))
            d=change.swapaxes(1,2)
            pred=private+(d@reader.issue()[...,None])[...,0]
            err=y-private
            out['links'].append(addr.astype('u1'))
            out['accept'].append(accepted)
            out['gain'].append((change*(2*err[:,None]-change)).mean(-1))
            out['loss'].append(((pred-y)**2).sum(1))
            out['sample'].append(pred[:,Q])
            out['private'].append((err**2).sum(1))
            out['local'].append(private[:,Q])
            reader.observe(d,err)
            net.resolve(t,c,x,z,y,private,change)
        for k,v in out.items():
            if k in ('private','local'):
                if kind: np.testing.assert_array_equal(rec[k],v)
                else:rec[k]=np.stack(v)
            else:rec[method+k]=np.stack(v)
    return [{k:v[:,j*n:(j+1)*n] for k,v in rec.items()} for j in range(len(seeds))]


def run(seeds,case):
    raw,extra=world.generate(seeds,case)
    physical=raw[:,:T,:,:6].reshape(len(seeds),T,128,72).swapaxes(-1,-2)
    del extra
    result=[dict(seed=s,case=case) for s in seeds]
    for n in SIZES:
        for a,b in zip(result,population(seeds,n,physical)):
            a.update({f'{n}_{k}':v for k,v in b.items()})
        print(case,seeds[0],n,flush=True)
    return result


def name(seed,case):
    return BASE/'runs'/f'{seed}_{case}.npz'


def load(seed,case):
    with np.load(name(seed,case)) as z:return dict(z)


if __name__=='__main__':
    for case in CASES:
        for j in range(0,len(SEEDS),4):
            for a in run(SEEDS[j:j+4],case):
                np.savez_compressed(name(a['seed'],case),**a)
