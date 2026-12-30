"""Can another reader recover the relation in exactly the same two coordinates?"""
import json
import numpy as np
from pm8.unit import bias,features,quant,ridge
from pm8.anticipation import choose
from run import BASE,SEEDS,DOMAINS,CUT,B,N,prior,weights
from score import masks,load

READERS=('original','full','balanced','nearest')


def candidates(s,state):
    end=s['last'][:,None]-np.arange(6)
    x=s['x'][end[:,:,None]-np.arange(6)]
    low=weights(state[0],s['lo'][end].reshape(-1,6)).reshape(len(end),6,6)
    return quant((x*low[:,:,:,None]).sum(2)),weights(state[1],s['hi'])


def calculate(a,s):
    ids=np.arange(CUT).reshape(N,B)[-4:,:-16].ravel()
    labels=a['labels'][-4:].ravel()
    same=(labels==a['train_truth'][ids]).mean()
    count=np.bincount(labels,minlength=6)
    x=features(quant(a['train_obs'][ids].astype(float)))
    v=features(quant(a['test_obs'][0].astype(float)))
    state=a['expect'][-1]
    def encode(f):
        return quant((f-state[:14])@state[14:42].reshape(14,2))
    old=encode(x)
    new=encode(v)
    target=np.eye(6)[labels]
    full=bias(v)@ridge(bias(x),target)
    w=np.sqrt(len(ids)/(6*count[labels]))[:,None]
    balanced=bias(new)@ridge(w*bias(old),w*target)
    center=(target.T@old)/np.maximum(1,count[:,None])
    distances=((new[:,None]-center)**2).sum(2)
    distances[:,count==0]=np.inf
    sel=[a['test_phase'][0,:,2],full.argmax(1),balanced.argmax(1),distances.argmin(1)]
    z,up=candidates(s,a['states'][-1])
    mask=masks(a)
    def measure(p):
        pred=choose(z,up,p)
        def saved(key):
            take=mask[key]
            y=s['y'][take]
            return 1-((pred[take]-y)**2).sum()/(y*y).sum()
        return [(p[mask['switch']]==s['phase'][mask['switch']]).mean(),saved('first'),saved('all')]
    return dict(count=count.tolist(),agreement=same,metrics=[measure(p) for p in sel])


def summarize(d):
    rows=[calculate(load(seed,d),prior.stream(seed,DOMAINS[1-DOMAINS.index(d)],True)) for seed in SEEDS]
    mean=np.mean([r['metrics'] for r in rows],0)
    return dict(mean=mean.tolist(),records=rows)


if __name__=='__main__':
    result={d:summarize(d) for d in DOMAINS}
    for d,r in result.items():
        print(d,np.round(r['mean'],3))
        print([min(v['count']) for v in r['records']])
    (BASE/'diagnostic.json').write_text(json.dumps(dict(readers=READERS,results=result),indent=2,allow_nan=False)+'\n')
