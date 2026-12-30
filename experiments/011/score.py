"""Paired, whole-lifetime uncertainty. Each domain gets its own decision."""
import json
import numpy as np
from run import BASE, DOMAINS, MODELS

SEEDS = range(81100,81120)


def load(s,d):
    with np.load(BASE/'runs'/f'{s}_{d}.npz') as data:
        return dict(data)


def savings(loss):
    return 1-loss/loss[...,-1:]


def interval(x):
    sample = np.random.default_rng(811).choice(x,(20000,len(x))).mean(1)
    return [x.mean(),*np.quantile(sample,[.025,.975])]


def summarize(domain):
    rows = [load(s,domain) for s in SEEDS]
    losses = np.stack([r['mse'] for r in rows])
    saved = savings(losses)
    test = saved[:,-1]
    pooled = savings(losses.mean(1))
    fail = np.array(SEEDS)[test[:,0]<.30].tolist()
    diffs = {MODELS[j]:interval(test[:,0]-test[:,j]) for j in range(1,5)}
    delta = interval(pooled[:,0]-pooled[:,5])
    share = test[:,0].mean()/test[:,7].mean()
    passed = (len(fail)<=4 and all(a[1]>0 for a in diffs.values()) and
              test[:,7].mean()>0 and share>=.75 and delta[0]>=-.05)
    return dict(passed=bool(passed),failed=fail,paired=diffs,share=share,vs_fixed=delta,
                final=interval(test[:,0]),pooled=pooled.mean(0).tolist(),
                trajectory=saved.mean(0).tolist(),probe=np.stack([r['probe'] for r in rows]).mean((0,3)).tolist(),
                unaligned_worse=int((test[:,6]<0).sum()),minimum=float(test[:,0].min()),
                worst=int(np.array(SEEDS)[test[:,6].argmin()]))


if __name__=='__main__':
    results = {d:summarize(d) for d in DOMAINS}
    (BASE/'summary.json').write_text(json.dumps(dict(models=MODELS,results=results),indent=2)+'\n')
    for d,r in results.items():
        print(d,{k:v for k,v in r.items() if k not in ('probe','trajectory')})
        print('first last',np.round(np.array(r['trajectory'])[[0,-1]],4))
        print('probe',np.round(np.array(r['probe'])[:,[0,6]],4).T)
