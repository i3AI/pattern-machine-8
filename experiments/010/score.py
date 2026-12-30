import json
import numpy as np
from run import BASE, SIZES, MODELS, SCREEN, SEARCH

SEEDS = range(81000,81020)


def load(seed,k):
    with np.load(BASE/'runs'/f'{seed}_{k}.npz') as data:
        return dict(data)


def interval(x):
    p = np.random.default_rng(810).choice(x,(20000,len(x))).mean(1)
    return [x.mean(),*np.quantile(p,[.025,.975])]


def saved(mse):
    return 1-mse/mse[...,-1:]


def summarize(k):
    rows = [load(s,k) for s in SEEDS]
    stable = np.array([a['path'][-1,a['stable']]>=0 for a in rows])
    out = dict(stable=int(stable.sum()), seconds=np.median(
        [a[c+'_seconds'] for a in rows for c in ('present','absent')],axis=0).tolist(),
        comparisons=[k*SCREEN+(k-1)*(SEARCH-SCREEN), (k-1)*SEARCH, k*(k-1)*SEARCH])
    for name in ('present','absent'):
        data = [{key[len(name)+1:]:v for key,v in a.items() if key.startswith(name+'_')} for a in rows]
        scores = saved(np.stack([v['mse'] for v in data]))
        accept = np.array([[v[f'accept_{j}'] for j in range(4)] for v in data])
        test = scores[:,1]
        out[name] = dict(mean=scores.mean(0).tolist(), admitted=accept.sum(0).tolist(),
                         vs_sparse=interval(test[:,0]-test[:,1]),increment=interval(test[:,0]-test[:,4]),
                         exhaustive=interval(test[:,2]-test[:,4]))
        if name=='present':
            exact = np.array([(np.sort(v['proposals'],axis=1)==np.sort(r['pair'])).all(1)
                              for v,r in zip(data,rows)])
            success = exact & accept
            out['first'] = int(sum(v['proposals'][0,0]==r['pair'][0] for v,r in zip(data,rows)))
            out['exact'] = exact.sum(0).tolist()
            out['success'] = success.sum(0).tolist()
            out['failed'] = np.array(SEEDS)[~success[:,0]].tolist()
            out['rank'] = float(np.median([1+np.sum(v['first'].max(1)>v['first'][r['pair'][0]].max())
                                            for v,r in zip(data,rows)]))
    a,b=out['present'],out['absent']
    out['pass']=bool(out['success'][0]>=16 and a['vs_sparse'][1]>0 and a['exhaustive'][0]>0
                     and a['increment'][0]>=.8*a['exhaustive'][0] and stable.sum()>=16
                     and b['admitted'][0]<=1 and b['increment'][0]>=-.02)
    return out


if __name__=='__main__':
    results={k:summarize(k) for k in SIZES}
    (BASE/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    for k,r in results.items():
        print(k,r['pass'],r['stable'],r['success'],r['first'],r['rank'],r['seconds'])
        print(np.round(r['present']['mean'],4),r['absent']['admitted'])
        print(r['present']['vs_sparse'],r['present']['increment'],r['present']['exhaustive'])
