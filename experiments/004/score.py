import json
import numpy as np
from run import BASE, CASES, DOMAINS, MODELS

SEEDS=range(80400,80420)

def load(domain):
    return {s:json.loads((BASE/'runs'/f'{s}_{domain}.json').read_text()) for s in SEEDS}

def interval(x):
    return [x.mean(),*np.quantile(np.random.default_rng(804).choice(x,(20000,len(x))).mean(1),[.025,.975])]

def summarize(d):
    mass=np.array([v['copy_mass'] for v in d.values()])
    result=dict(mean_mass=mass.mean(),minority=int(sum(mass<.5)),failures=[s for s,m in zip(SEEDS,mass) if m>=.5])
    for case in CASES:
        def values(stat):
            return np.array([[np.mean(r['cases'][case]['models'][m][stat]) for m in MODELS] for r in d.values()])
        late=values('later')
        result[case]=dict(early=values('early').mean(0).tolist(),later=late.mean(0).tolist(),
            vs_equal=interval(late[:,1]-late[:,3]),vs_linear=interval(late[:,2]-late[:,3]),
            fallback=values('fallback').mean(0).tolist(),copy_use=values('mass').mean(0).tolist())
    result['pass']=bool(result['minority']>=16 and result['copies']['vs_equal'][1]>0 and
                        result['copies']['vs_linear'][1]>0 and
                        min(result[k]['vs_equal'][0] for k in ['clean','turn','single'])>=-.03)
    return result

if __name__=='__main__':
    results={k:summarize(load(k)) for k in DOMAINS}
    (BASE/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    for k,r in results.items():
        print(k,r['mean_mass'],r['minority'],r['failures'],r['pass'])
        for c in CASES:
            print(c,*[np.round(r[c][v],4) for v in ['later','vs_equal','vs_linear','copy_use']])
