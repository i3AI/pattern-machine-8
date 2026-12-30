"""Decisions use paired lifetimes, never individual observations as replicates."""
import json
import numpy as np
from run import BASE,MODELS,DOMAINS,GROUPS

SEEDS=range(81200,81220)


def load(seed,d):
    with np.load(BASE/'runs'/f'{seed}_{d}.npz') as r:
        return dict(r)


def savings(mse):
    return 1-mse/mse[...,9:10,:]


def summarize(d):
    entries=[load(s,d) for s in SEEDS]
    values=savings(np.stack([v['mse'] for v in entries]))
    n=np.stack([v['counts'] for v in entries])
    ids=np.random.default_rng(812).integers(len(entries),size=(20000,len(entries)))
    def interval(x):
        return np.stack([x.mean(0),*np.quantile(x[ids].mean(1),[.025,.975],axis=0)],axis=-1)
    paired = {name:interval(values[:,:,0]-values[:,:,k]) for k,name in enumerate(MODELS) if k}
    wins = np.all(values[:,0,0]>values[:,0,3],axis=1)
    test={f'positive_vs_{k}':bool((paired[k][0,:,1]>0).all()) for k in ['raw','bottom','delayed']}
    test.update(positive_vs_prior=bool(paired['prior'][0,0,1]>0),
                weak=bool((paired['bottom'][1,:,0]>=[.04,.06]).all()),
                clear_reversal=bool((paired['bottom'][3,:,0]>=-.03).all()),
                direct=bool(paired['direct'][0,0,0]>=-.03),lifetimes=bool(wins.sum()>=16))
    # Post-hoc description of magnitude, never used to select or change a model.
    def power(v):
        raw=v['codes'][[0,2,3]].astype(float)/10.5-3
        return np.array([(raw[:,g]**2).mean((1,2)) for g in v['categories']])
    return dict(mean=values.mean(0).tolist(),ci=interval(values[:,:,0]).tolist(),
                paired={k:v.tolist() for k,v in paired.items()},gates=test,passed=all(test.values()),
                counts=n.sum(0).tolist(),minimum=n.min(0).tolist(),
                failed=np.array(SEEDS)[~wins].tolist(),power=np.mean([power(v) for v in entries],0).tolist(),
                vs_raw_wins=int(np.all(values[:,0,0]>values[:,0,2],axis=1).sum()),
                worst=int(np.array(SEEDS)[np.argmin(values[:,3,0,1]-values[:,3,2,1])]))


if __name__=='__main__':
    results={d:summarize(d) for d in DOMAINS}
    (BASE/'summary.json').write_text(json.dumps(dict(models=MODELS,groups=GROUPS,results=results),indent=2)+'\n')
    for d,r in results.items():
        print(d,r['gates'],r['failed'],r['vs_raw_wins'],r['counts'],r['minimum'],r['worst'])
        print(np.round(np.array(r['mean']).transpose(0,2,1)*100,2))
        print('paired vs raw',np.round(np.array(r['paired']['raw'])*100,2))
        print('power',np.round(r['power'],3))
