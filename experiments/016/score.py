"""The two histories are paired within a seed, not independent replicates."""
import json
import numpy as np
from run import BASE,DOMAINS,MODELS,POLICIES

SEEDS=range(81600,81620)
WINDOWS=((0,41),(0,20),(20,22),(22,30),(31,33),(31,41),(39,41))


def load(seed,d,h):
    with np.load(BASE/'runs'/f'{seed}_{d}_{h}.npz') as data:
        return dict(data)


def gain(loss):
    return 1-loss/loss[...,-1:]


def paired(a,b):
    return ((a[:,0]>=.30)&(b[:,1]>=.30))|((a[:,1]>=.30)&(b[:,0]>=.30))


def metrics(r):
    h=int(r['history'])
    base=r['future'][:,-1].sum(-1)
    stored=1-r['versions'].sum(-1)/base[:,None,None]
    order=[h,1-h,2]
    changes=np.stack([[len(set(new[new>=0])-set(old[old>=0])) for old,new in zip(x,x[1:])]
                      for x in r['slots'].transpose(1,0,2)])
    return dict(early=paired(*r['early']),final=paired(stored[h],stored[2]),
                rare_pair=paired(stored[1-h],stored[2]),stored=stored[order].max(2),
                pre=r['early'].max(2),future=gain(r['future'].sum(-1))[order],
                fast=gain(r['future'][:,:,:4].sum(-1))[order],
                phases=gain(np.stack([r['loss'][i:j].sum(0) for i,j in WINDOWS])),
                turnover=changes.sum(1),occupancy=(r['slots'][:-1]>=0).sum(2).mean(0))


def summarize(d):
    pairs=[[metrics(load(s,d,h)) for h in (0,1)] for s in SEEDS]
    values={k:np.stack([[item[k] for item in pair] for pair in pairs]) for k in pairs[0][0]}
    ids=np.random.default_rng(816).integers(20,size=(20000,20))
    def ci(x):
        return [x.mean(),*np.quantile(x[ids].mean(1),[.025,.975])]
    assert (values['early'][:,0]==values['early'][:,1]).all()
    output=dict(mean={k:x.mean((0,1)).tolist() for k,x in values.items()},
                early=values['early'][:,0].sum(0).tolist(),
                final=values['final'].all(1).sum(0).tolist(),
                by_history=values['final'].sum(0).tolist(),
                rare_pair=values['rare_pair'].all(1).sum(0).tolist())
    f=values['future'].mean(1)
    output['either']=f[:,:2].mean((0,1)).tolist()
    for j,key in enumerate(POLICIES[:2]):
        diff=dict(recent=ci(f[:,0,j]-f[:,0,2]),age=ci(f[:,0,j]-f[:,0,3]),
                  other=ci(f[:,0,j]-f[:,0,1-j]),sensitivity=ci(f[:,0,j]-f[:,1,j]))
        gates=dict(early=output['early'][j]>=16,final=output['final'][j]>=16,
                   recent=diff['recent'][1]>0,age=diff['age'][1]>0,
                   history=diff['sensitivity'][1]>0,continuation=f[:,2,j].mean()>=.30)
        output[key]=dict(passed=all(gates.values()),gates={k:bool(v) for k,v in gates.items()},
                         paired=diff,return_ci=ci(f[:,0,j]),
                         failed_early=np.array(SEEDS)[~values['early'][:,0,j]].tolist(),
                         failed_pair=np.array(SEEDS)[~values['final'][:,:,j].all(1)].tolist(),
                         worst=int(np.array(SEEDS)[f[:,0,j].argmin()]))
    return output


if __name__=='__main__':
    results={d:summarize(d) for d in DOMAINS}
    (BASE/'summary.json').write_text(json.dumps(dict(models=MODELS,windows=WINDOWS,results=results),indent=2)+'\n')
    for d,r in results.items():
        print(d,{k:v for k,v in r.items() if k!='mean'})
        for k in ('future','fast','phases','pre','stored','turnover'):
            print(k,np.round(np.array(r['mean'][k])*(1 if k=='turnover' else 100),2))
