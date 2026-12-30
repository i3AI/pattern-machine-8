import json
import numpy as np
from run import BASE, MODELS

SEEDS = range(80800,80820)


def load(seed):
    with np.load(BASE/'runs'/f'{seed}.npz') as data:
        return dict(data)


def saved(mse):
    return 1 - mse/mse[..., -1:]


def interval(x):
    sample = np.random.default_rng(808).choice(x, (20000,len(x))).mean(1)
    return [x.mean(), *np.quantile(sample,[.025,.975])]


def summarize():
    test, previous = [], []
    for seed in SEEDS:
        with np.load(BASE/'runs'/f'{seed}.npz') as data:
            test.append(data['test'])
            previous.append(data['original'])
    final = saved(np.stack(test))
    time = np.stack(previous)
    updating = saved(time[:,:5].mean(1))
    ab = final[:,:2].mean(1)
    stats = dict(mean=final.mean(0).tolist(), updating=updating.mean(0).tolist(),
                 trajectory=saved(time).mean((0,2)).tolist())
    for label, m in zip(('original','common','contrast'),(ab,final[:,2],final[:,3])):
        stats[label] = {k:interval(m[:,0]-m[:,i]) for i,k in enumerate(MODELS)}
    stats['change'] = interval(ab[:,0]-saved(time[:,0]).mean(1)[:,0])
    positive = (final[:,:3,0]>0).all(1)
    stats['failures'] = np.array(SEEDS)[~positive].tolist()
    stats['useful'] = bool((final[:,:3,0].mean(0)>.30).all() and positive.sum()>=16
                           and stats['change'][0]>=-.05 and stats['common']['one'][1]>0)
    def better(k):
        return stats['common'][k][1]>0 and stats['original'][k][0]>=-.05
    stats['prefer_shared'] = bool(stats['useful'] and better('narrow') and better('coarse'))
    stats['prefer_separate_whitening'] = bool(better('pooled'))
    return stats


if __name__ == '__main__':
    result = summarize()
    (BASE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(MODELS)
    print(np.round(result['mean'],4))
    print(np.round(result['trajectory'],3))
    for key in ('original','common','contrast'):
        print(key,{k:np.round(v,4).tolist() for k,v in result[key].items()})
    print(list(result.items())[-5:])
