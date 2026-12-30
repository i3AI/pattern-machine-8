import importlib.util
from pathlib import Path
import numpy as np
from pm8.partial import Sparse

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('dense',BASE.parent/'036'/'run.py')
dense=importlib.util.module_from_spec(spec)
spec.loader.exec_module(dense)
N,B,CASES=dense.N,dense.B,dense.CASES
SEEDS=range(83700,83720)
METHODS=['Project','Recall','Teach','Zero','Cross','Current','Blind','Old','Late','Local','Dense']
ENDS=[0,1,2,3,8,9,10,11]


def world(seed,case):
    a=dense.world(seed,case)
    a['ref']=np.random.default_rng([seed,36]).integers(4,size=N).astype('b')+4
    a['end']=np.random.default_rng([seed,37]).integers(4,size=N).astype('b')+8*(a['schedule']>=2).astype('b')
    return a


def sparse(records):
    n=len(records)
    def stack(k):return np.stack([a[k] for a in records])
    i=np.arange(n)
    x,y,b,e,d=map(stack,('x','y','ref','end','schedule'))
    learner=Sparse(stack('init'))
    pred=np.empty((n,N,2,10,4),'f')
    raw=np.empty((n,N,5,2),'f')
    gain=np.empty((n,N//4,5),'f')
    obs=np.empty((n,N,3))
    snap=[]
    for t in range(N):
        j=t%4
        if t%1024==0:snap.append(learner.checkpoint())
        if t==B:learner.capture()
        if not j:
            learner.issue(t)
            raw[:,t:t+4]=learner.p.swapaxes(1,2)
            gain[:,t//4]=learner.g
        ref=b[:,t]
        end=e[:,t]
        states=learner.observe_early(j,ref,x[i,t,ref],y[i,t,ref])
        obs[:,t,:2],obs[:,t,2]=learner.early[2:4]
        pred[:,t]=learner.read(x[:,t,ENDS],states)
        learner.resolve(j,end,x[i,t,end],y[i,t,end],(d[:,t]==1)|(d[:,t]==2))
    snap.append(learner.checkpoint())
    return dict(pred=pred,raw=raw,gain=gain,obs=obs,state=np.stack(snap,1))


def run(records):
    result=sparse(records)
    comparisons=dense.run(records)
    allruns=[]
    for i,other in enumerate(comparisons):
        row={k:v[i] for k,v in result.items()}
        assert np.array_equal(records[i]['ref'],other['pick']+4)
        row['pred']=np.concatenate([row['pred'],other['pred'][:,:,0:1]],2)
        row['dense_state']=other['state']
        allruns.append(row)
    return allruns


def load(seed,case):
    with np.load(BASE/'runs'/f'{seed}_{case}.npz') as z:return dict(z)


if __name__=='__main__':
    records=[world(s,c) for s in SEEDS for c in CASES]
    for a,row in zip(records,run(records)):
        np.savez_compressed(BASE/'runs'/f"{a['seed']}_{a['case']}.npz",**a,**row)
        print(a['seed'],a['case'],flush=True)
