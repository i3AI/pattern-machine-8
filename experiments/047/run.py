from pathlib import Path
import sys,copy,importlib.util
import numpy as np
from pm8.pairing import identity,choose,forecast,interpret
from pm8.evidence import Ridge
from pm8.referral import Trials
from pm8.preview import sample,describe

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('population',BASE.parent/'045/run.py')
world=importlib.util.module_from_spec(spec)
spec.loader.exec_module(world)
SEEDS=range(84700,84720)
CASES=world.CASES
N=36
Q=[17,57]
METHODS=['Direct','Known','Shared12','Own12','Veto12','Shared36','Own36','Veto36']
MODES=['Live','Frozen']


def schedule(r,w):
    p=r.permutation(w)
    offers=np.empty((w-1,w),int)
    for j in range(w-1):
        offers[j,p]=p[::-1]
        p[1:]=np.roll(p[1:],1)
    return offers[np.arange(48*3)%(w-1)].reshape(48,3,w).transpose(0,2,1)


def config(seed):
    cfg=world.settings(seed)
    r=np.random.default_rng([seed,47])
    pairs=np.stack([r.permutation(12).reshape(6,2)+12*k for k in range(3)])
    known=np.empty(N,int)
    known[pairs]=pairs[:,:,::-1]
    left,right=pairs[:,:2].reshape(-1,2).T
    angle=r.uniform(np.pi/4,np.pi/2,6)*r.choice([-1,1],6)
    partner,c,s=identity(N)
    partner[left],partner[right]=right,left
    c[left]=c[right]=np.cos(angle)
    s[left],s[right]=np.sin(angle),-np.sin(angle)
    cfg.update(known=known,partner=partner,c=c,s=s)
    for w in (12,36):
        cfg[str(w)]=np.concatenate([schedule(r,w)+k for k in range(0,36,w)],1)
    return cfg


def run(seeds,case):
    cfg=[config(s) for s in seeds]
    cat=lambda key:np.concatenate([a[key] for a in cfg])
    m=len(cfg)*N
    i=np.arange(m)
    offset=i//N*N
    raw=np.take_along_axis(world.physical(seeds,case,False),cat('layout').reshape(1,-1,N,1),axis=2).reshape(128,m,128)
    truth=(cat('partner')+offset,cat('c'),cat('s'))
    probes={w:np.concatenate([a[w] for a in cfg],1)+offset[:,None] for w in ('12','36')}
    known=(cat('known')+offset)[:,None]
    ranks=np.concatenate([a['ranks'] for a in cfg],1)
    x=raw.astype(float)
    x[96:112]=[interpret(v,truth) for v in x[96:112]]
    data=dict(raw=raw)
    def part(state,b,e,method,frozen=False):
        net,reader,old=state
        key=('Pre' if b==0 else ('Frozen' if frozen else 'Live')+'_'+method)+'_'
        fields=['links','loss','sample']
        if method!='Direct':fields+=['pair','cs','gain']
        rec={k:[] for k in fields}
        for t in range(b,e):
            if t%2==0 and not frozen:
                if t:net.promote()
                opts=sample(i%N,net.peers[:,:2],ranks[t//2])
                if t:
                    prev=x[t-1,:,-32:]
                    feat=describe(prev,prev[offset[:,None]+opts])
                    net.peers[:,2]=opts[i,feat[:,:,9:].max(2).argmax(1)]
                else:net.peers[:,2]=opts[:,0]
            addr=offset[:,None]+net.peers
            weights=(*net.weights(net.priority),reader.issue())
            new=old
            if method!='Direct':
                offers=known if method=='Known' else probes[method[-2:]][t-80]
                mode=method if method=='Known' else method[:-2]
                new,gain=choose(x[t],addr,weights,offers,old,mode,truth[0])
                rec['pair'].append((new[0]-offset).astype('u1'))
                rec['cs'].append(np.column_stack(new[1:]))
                rec['gain'].append(gain.astype('f'))
            pred,res,d,a,z,y=forecast(x[t],addr,weights,old,new)
            loss=(pred-x[t,:,7:])**2
            rec['links'].append(net.peers.astype('u1'))
            rec['loss'].append(np.column_stack([loss[:,:29].sum(1),loss[:,29:].sum(1)]))
            rec['sample'].append(pred[:,Q])
            if not frozen:
                reader.observe(d.swapaxes(1,2),res)
                net.resolve(t,net.priority,a,z,y,y-res,d)
            old=new
        data.update({key+k:np.stack(v) for k,v in rec.items()})
        return net,reader,old

    init=Trials(cat('first')),Ridge(m,3),identity(m)
    common=part(init,0,80,'Direct')
    for method in METHODS:
        if method=='Direct':
            # Save the uninterrupted raw learner at 95 for the fixed-reader comparison.
            anchor=part(copy.deepcopy(common),80,96,'Direct')
            early={k:data[k] for k in data if k.startswith('Live_Direct_')}
            part(copy.deepcopy(anchor),96,128,'Direct')
            for k,v in early.items():data[k]=np.concatenate([v,data[k]])
        else:part(copy.deepcopy(common),80,128,method)
        part(copy.deepcopy(anchor),96,128,method,True)
        print(case,seeds[0],method,flush=True)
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
