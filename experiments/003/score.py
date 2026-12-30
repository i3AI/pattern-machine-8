import json
import numpy as np
from run import BASE,CASES,MODELS

SEEDS=range(80300,80320)

def paired(x):
    draws=np.random.default_rng(803).choice(x,(20000,len(x))).mean(axis=1)
    return [np.mean(x),*np.quantile(draws,[.025,.975])]

def load():
    return {s:json.loads((BASE/'runs'/f'{s}.json').read_text()) for s in SEEDS}

def summary(data):
    report={}
    passing=np.ones(len(SEEDS),dtype=bool)
    for case in CASES:
        def column(k):
            return np.array([[v[k] for v in d['cases'][case]] for d in data.values()]).mean(axis=1)
        correct=column('correct')
        early=column('early')
        later=column('later')
        ok=correct>=(.95 if case=='stable' else .80)
        if case in ('private','world','stable'):passing &= ok
        report[case]=dict(accuracy=correct.mean(),passes=int(ok.sum()),
                     failed_seeds=[s for s,o in zip(SEEDS,ok) if not o],
                     length=column('length_correct').mean(),local_alarm=column('local_alarm').mean(),
                     early=dict(zip(MODELS,early.mean(axis=0))),later=dict(zip(MODELS,later.mean(axis=0))),
                     against_single=paired(later[:,0]-later[:,3]),against_average=paired(later[:,1]-later[:,3]))
    report['joint_passes']=int(passing.sum())
    return report

if __name__=='__main__':
    result=summary(load())
    (BASE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for c in CASES:
        v=result[c]
        print(c,v['passes'],v['accuracy'],v['length'],v['local_alarm'], np.round(list(v['early'].values()),4),np.round(list(v['later'].values()),4),np.round(v['against_average'],5),np.round(v['against_single'],5))
    print('joint',result['joint_passes'])
