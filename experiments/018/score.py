"""Macro-average paired cases within each lifetime, then resample lifetimes."""
import json
import numpy as np
from run import path,BASE,MODELS,LOCAL,DOMAINS,SEEDS,CASES,CUT


def load(s,d):
    with np.load(path(s,d)) as a:
        return dict(a)


def saved(loss):
    return 1-loss/loss[...,LOCAL,None]


def metrics(r):
    a=r['at']
    l,m,f,g,end=r['probes'].T
    y=r['y']
    errors=((r['pred']-y[:,a-CUT,None])**2).sum(-1)
    bg=~((a[:,None]>=l)&(a[:,None]<end)).any(1)
    target=y[:,r['probes'][:,2:4]-CUT]
    pair=((r['scored']-target[:,:,:,None])**2).sum(-1)
    total=saved(pair.sum((1,2)))
    def match(t):
        hits=np.searchsorted(a,t)
        ok=np.isin(t,a)
        return hits.clip(0,len(a)-1),ok
    i,ok=match(f)
    j,jok=match(g)
    starts=(r['age'][:,i]==1)&ok
    carried=(r['age'][:,j]==2)&jok
    chosen=r['chosen'][:,j]&carried
    hidden=np.linalg.norm(r['signals'][0,m-CUT]-r['signals'][0,l-CUT],axis=1)<1e-10
    return dict(primary=total.mean(0),cases=total,steps=saved(pair.sum(1)),
                all=saved(errors.sum(1)),bg=saved(errors[:,bg].sum(1)),
                proposals=starts.sum(1),carried=carried.sum(1),chosen=chosen.sum(1),
                quiet_chosen=r['chosen'][:,bg].sum(1),bg_n=bg.sum(),pulses=len(a),
                detected=[ok.sum(),jok.sum()],hidden=hidden.sum(),n=len(f),
                local_mse=pair[:,:,:,LOCAL].mean((1,2))/2)


def summarize(d):
    records=[metrics(load(s,d)) for s in SEEDS]
    x={k:np.array([r[k] for r in records]) for k in records[0]}
    boot=np.random.default_rng(818).integers(20,size=(20000,20))
    def ci(a):
        return [a.mean(),*np.quantile(a[boot].mean(1),[.025,.975])]
    diff={MODELS[k]:ci(x['primary'][:,0]-x['primary'][:,k]) for k in range(1,len(MODELS))}
    cases={label:ci(x['cases'][:,i,0]-x['cases'][:,i,1]) for i,label in enumerate(CASES)}
    cases['background']=ci((x['bg'][:,:,0]-x['bg'][:,:,1]).mean(1))
    frozen=ci(x['primary'][:,-1]-x['primary'][:,1])
    failed=np.array(SEEDS)[x['primary'][:,0]<=x['primary'][:,1]].tolist()
    gates={k:diff[k][1]>0 for k in MODELS[1:5]}
    gates.update(wins=len(failed)<=4,benefit=diff['plain'][0]>=.05,
                 repeat=cases['repeat'][0]>=.10,original=frozen[0]>0)
    for k in ('brief','sustained','background'):
        gates[k]=cases[k][0]>=-.03
    return dict(mean={k:v.mean(0).tolist() for k,v in x.items() if k in
                      ('primary','cases','steps','all','bg','local_mse')},
                counts={k:v.sum(0).tolist() for k,v in x.items() if k not in
                        ('primary','cases','steps','all','bg','local_mse')},
                gaps=diff,conditional=cases,original=frozen,failed=failed,
                passed=all(gates.values()),gates={k:bool(v) for k,v in gates.items()},
                per_seed=x['primary'].tolist())


if __name__=='__main__':
    out={d:summarize(d) for d in DOMAINS}
    for d,r in out.items():
        print(d,r['gates'],r['failed'],r['counts'])
        for key,v in r['mean'].items():
            print(key,np.round(np.array(v)*100,2))
        for k,v in {**r['gaps'],**r['conditional'],'first':r['original']}.items():
            print(k,np.round(np.array(v)*100,2))
    (BASE/'summary.json').write_text(json.dumps(dict(models=MODELS,cases=CASES,
        results=out),indent=2)+'\n')
