import json
import numpy as np
from run import BASE, CHANGES, BOUNDARIES, E, N, CASES

SEEDS = range(80900,80920)
WINDOWS = dict(whole=(0,N), start=(0,E), established=(6*E,N), middle=tuple(CHANGES),
               return_phase=(CHANGES[1],N), first_change=(CHANGES[0],CHANGES[0]+2*E),
               second_change=(CHANGES[1],CHANGES[1]+2*E))


def load(seed,case):
    with np.load(BASE/'runs'/f'{seed}_{case}.npz') as f:
        return dict(f)


def savings(r,begin,end):
    assert begin in r['edges'] and end in r['edges']
    use = (r['edges'][:-1]>=begin) & (r['edges'][1:]<=end)
    mse = r['sums'][:,use].sum(1)/(end-begin)
    return 1-mse/mse[4]


def interval(x):
    draws = np.random.default_rng(809).choice(x,(20000,len(x))).mean(1)
    return [x.mean(),*np.quantile(draws,[.025,.975])]


def connectivity(r):
    paths = r['paths']
    stable = paths[:,:,r['order']<2]
    keep = []
    for t in CHANGES:
        pre = stable[:,(t-1)//E]
        after = stable[:,(t+6*E-1)//E]
        keep.append(((pre>=0)&(pre==after)).any(1))
    correct, delay = [], []
    for source,begin,end in zip([2,3,2], BOUNDARIES, BOUNDARIES[1:]):
        active = paths[:,:,np.where(r['order']==source)[0][0]]>=0
        good = np.repeat(active & (stable>=0).any(2),E,axis=1)
        correct.append(good[:,end-6*E:end].mean(1))
        delay.append([int(row.argmax()) if row.any() else -1 for row in good[:,begin:end]])
    first = [int(row.argmax()*E) if row.any() else N for row in (paths>=0).any(2)]
    return np.array(correct),np.array(keep),np.array(delay),np.array(first)


def summarize(case):
    records = [load(s,case) for s in SEEDS]
    windows = {k:np.stack([savings(r,*sl) for r in records]) for k,sl in WINDOWS.items()}
    correct,keep,delay,first = [np.stack(v) for v in zip(*(connectivity(r) for r in records))]
    qualified = (correct>=.8).all(1)
    established = windows['established']
    locked = interval(windows['middle'][:,0]-windows['middle'][:,2])
    marginal = interval(established[:,0]-established[:,1])
    reference = established[:,3].mean()
    produced = np.stack([(r['paths']>=0).sum(2).mean(1) for r in records])
    probes = np.stack([(r['probes']>=0).mean(1) for r in records])
    mean_delay = [[float(np.median(y[y>=0])) if np.any(y>=0) else None for y in x.T]
                  for x in delay.transpose(1,0,2)]
    out = dict(windows={k:v.mean(0).tolist() for k,v in windows.items()},
               vs_locked=locked,vs_marginal=marginal, coverage=correct.mean(0).tolist(),
               qualified=qualified.sum(0).tolist(), retention=keep.mean((0,1)).tolist(),
               failures=np.array(SEEDS)[~qualified[:,0]].tolist(),
               retained_by_change=keep.sum(0).tolist(),
               retention_failures=[np.array(SEEDS)[~k].tolist() for k in keep[:,:,0].T],
               median_recovery=mean_delay, unresolved=(delay<0).sum(0).tolist(),
               unresolved_seeds=[np.array(SEEDS)[k<0].tolist() for k in delay[:,:,0].T],
               first=first.mean(0).tolist(), production_bits=(12*produced.mean(0)).tolist(),
               search_bits=(12*probes.mean(0)).tolist())
    out['pass'] = bool(case!='interaction' and locked[1]>0 and marginal[1]>0 and
                       established[:,0].mean()>=.8*reference and qualified[:,0].sum()>=16
                       and keep[:,:,0].mean()>=.9)
    return out


if __name__=='__main__':
    result = {case:summarize(case) for case in CASES}
    (BASE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for case,r in result.items():
        print(case,r['pass'])
        for k,v in r['windows'].items():print(k,np.round(v,4))
        for k in ['vs_locked','vs_marginal','qualified','retention','median_recovery',
                  'unresolved','first','production_bits','coverage']:
            print(k,r[k])
