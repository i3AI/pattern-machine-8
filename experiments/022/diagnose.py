"""Retrospective upper bound on gain-only repair. Never used in the primary scores."""
import json
import numpy as np
from pm8.unit import bias,features,quant
from score import load,world,BASE,SEEDS,DOMAINS,AGES,TEST,B,METHODS


def weights(state,q):
    return bias(quant((features(q)-state[:27])@state[27:81].reshape(27,2)))@state[81:].reshape(3,6)


def observe(a,w):
    test=w['test'][1]
    y=test['y'][5:]
    p=a['transfer'][:,1,:,1:].astype(float)
    gain=np.maximum(0,(p*y[:,None]).sum((1,3)))/(p*p).sum((1,3)).clip(1e-12)
    def saved(t,z):
        return 1-((t-z[:,None])**2).sum((1,3))/(z*z).sum()
    ref=w['hi']['w'][-B:][5:]
    start=[]
    alignment=[]
    for j,k in enumerate(AGES):
        sy=w['train']['y'][B*k+TEST]
        sp=a['pred'][:,k,5:,j+1].astype(float)
        start.append(1-((sp-sy)**2).sum((1,2))/(sy*sy).sum())
        up=np.stack([weights(s,test['hi'][5:]) for s in a['states'][:,k-1,1]])
        alignment.append(np.abs((up*ref).sum((1,2)))/np.sqrt((ref*ref).sum()*(up*up).sum((1,2))))
    return dict(first=np.stack(start,1),last=saved(p,y),bound=saved(p*gain[:,None,:,None],y),
                gain=gain,cos=np.stack(alignment,1))


def summary(d):
    rows=[observe(load(seed,d),world(seed,d)) for seed in SEEDS]
    raw={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    started=raw['first']>=.30
    kept=started&(raw['last']>=.30)
    return dict(means={k:v.mean(0).tolist() for k,v in raw.items()},
                started=started.sum(0).tolist(),kept=kept.sum(0).tolist(),
                records={k:v.tolist() for k,v in raw.items()})


if __name__=='__main__':
    result={d:summary(d) for d in DOMAINS}
    for d,r in result.items():
        print(d)
        for m in range(2):
            print(METHODS[m],r['started'][m],r['kept'][m])
            for k,v in r['means'].items():
                print(k,np.round(v[m],3))
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
