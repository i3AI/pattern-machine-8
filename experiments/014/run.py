"""Replace a scheduled handoff by prospective scoring of local messages."""
from importlib import import_module
from pathlib import Path
import sys
import numpy as np
from pm8.adoption import Connection, Staged, combine, emit
from pm8.connections import history
from pm8.unit import bias,quant,ridge,taps

prev=import_module('experiments.011.run')
BASE=Path(__file__).resolve().parent
DOMAINS,block,B,START=prev.DOMAINS,prev.block,prev.B,prev.START
MODES=('immediate','delayed')
RULES=('anchor','moving','lock','latest','calendar','informed')
LENGTH=32
SAMPLE=np.arange(0,B,256)


def world(seed,d,mode):
    rng=np.random.default_rng(seed)
    n=START+LENGTH*B+1
    lag=rng.integers(1,5,2)
    if d=='symbols':
        clean=rng.choice([-1.,1.],(3,n,2))
        factors=np.stack([x*np.roll(x,h,0) for x,h in zip(clean,lag)])
        signal=factors.prod(0)
    else:
        phase=rng.uniform(-np.pi,np.pi,(3,n))
        diff=np.stack([x-np.roll(x,h) for x,h in zip(phase,lag)])
        clean=prev.circle(phase)
        factors=prev.circle(diff)
        signal=prev.circle(diff.sum(0))
    signal[:max(lag)]=0
    slow=np.cumprod(np.where(rng.random((n,2))<.01,-1.,1.),0)
    onset=int(rng.integers(6*B,8*B)) if mode=='delayed' else 0
    # Use a separate random stream so the onset draw cannot change the world.
    mix=np.random.default_rng(seed+100000)
    offset=np.arange(n)-START
    absent=((offset<onset)&(mode=='delayed'))|((offset>=19*B)&(offset<23*B))
    clean[1,absent]=clean[2,absent]
    def observe(z):
        frame=np.linalg.qr(mix.normal(size=(2,2)))[0]
        return z @ frame+mix.normal(0,.06,z.shape)
    x=np.stack([observe(z) for z in clean[:2]])
    y=observe(2.5*slow+np.vstack([np.zeros((1,2)),signal[:-1]]))
    return x,y,onset,lag


def pack(reader):
    if reader is None:
        return np.zeros(48)
    mu,p=reader.projection
    return np.concatenate([mu,p.ravel(),reader.head.ravel()])


def initial(seed):
    rng=np.random.default_rng(seed+200000)
    return [(np.zeros(65),np.linalg.qr(rng.normal(size=(65,2)))[0]) for _ in range(2)]


def run(seed,d,mode,source=None,stop=LENGTH):
    x,y,onset,lag=world(seed,d,mode) if source is None else source
    init=initial(seed)
    arms=[Connection(k,init) for k in RULES[:4]]+[Staged(init,0),Staged(init,(onset+B-1)//B)]
    base=np.zeros((13,2))
    base[:2]=np.eye(2)
    data={k:[] for k in ('lower','active','trial','first','first_base','pred','original','mse','old_mse',
                         'old_ref','test_mse','base','input','reading','target','sent','alone','ref','trial_sample')}
    for i in range(stop):
        t=block(i)
        local=[history(stream,t) for stream in x]
        context=bias(taps(y,t))
        unaided=context @ base
        # Generate all forecasts before outcomes enter training.
        state=[]
        for arm in arms:
            z=[emit(a,p) for a,p in zip(local,arm.lower)]
            joint=combine(z)
            def predict(reader,baseline):
                return baseline if reader is None else baseline+reader.predict(joint)
            live=predict(arm.active,unaided)
            trial=predict(arm.trial,unaided)
            original_base=unaided if arm.first is None else context @ arm.base
            original=predict(arm.first,original_base)
            state.append((z,joint,live,trial,original_base,original))
        target=y[t+1]
        residual=target-unaided
        teacher=quant(residual/np.sqrt((residual**2).mean(0)))
        def loss(v):
            return ((target-v)**2).mean()
        ref=loss(unaided)
        record=dict(base=base,ref=ref,alone=unaided[SAMPLE],input=x[:,t[SAMPLE]],
                    reading=y[t[SAMPLE]],target=target[SAMPLE])
        per=[k for k in data if k not in record]
        for k in per:
            record[k]=[]
        for arm,(z,joint,live,trial,ob,original) in zip(arms,state):
            stats=dict(lower=prev.pack(arm.lower),active=pack(arm.active),trial=pack(arm.trial),
                       first=pack(arm.first),first_base=base if arm.first is None else arm.base,
                       pred=live[SAMPLE],original=original[SAMPLE],trial_sample=trial[SAMPLE],
                       mse=loss(live),old_mse=loss(original),old_ref=loss(ob),test_mse=loss(trial),
                       sent=np.stack([v[SAMPLE] for v in z]))
            for k in per:
                record[k].append(stats[k])
            if i==LENGTH-1:
                continue
            if isinstance(arm,Connection):
                arm.update(local,z,joint,teacher,residual,base,1-stats['mse']/ref,1-stats['test_mse']/ref)
            else:
                arm.update(i,local,z,joint,teacher,residual)
        for k in data:
            data[k].append(np.asarray(record[k]))
        if i<LENGTH-1:
            base=ridge(context,target)
    return dict(seed=seed,domain=d,mode=mode,onset=onset,lag=lag,**{k:np.stack(v) for k,v in data.items()})


if __name__=='__main__':
    seed=int(sys.argv[1])
    for d in DOMAINS:
        for mode in MODES:
            r=run(seed,d,mode)
            np.savez_compressed(BASE/'runs'/f'{seed}_{d}_{mode}.npz',**r)
            print(seed,d,mode,np.round(1-r['mse'].sum(0)/r['ref'].sum(),3),flush=True)
