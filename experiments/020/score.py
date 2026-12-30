"""Report settings separately. Pair all comparisons within an independent seed."""
import json
import numpy as np
from run import BASE,SEEDS,DOMAINS,METHODS,LOCAL,path

KEYS=[(t,d) for t in DOMAINS for d in DOMAINS]


def load(s,t,d):
    with np.load(path(s,t,d)) as data:
        return dict(data)


def saved(loss):
    return 1-loss/loss[LOCAL]


def metrics(a):
    held=a['odd']
    single=a['votes'][:,0]==a['votes'][:,1]
    error=((a['pred']-a['target'][:,None])**2).mean(2)
    result={k:saved(error[mask].mean(0)) for k,mask in
            [('seen',~held),('held',held),('single',held&single),('split',held&~single)]}
    result.update(mse=error[held].mean(0),single_n=(held&single).sum(),
                  swapped=saved(((a['pred'][held]-a['swapped'][held,None])**2).mean((0,2))),
                  early=saved(a['training'][0]),late=saved(a['training'][-2:].sum(0)))
    delta=a['edits']-a['pred'][None,held]
    response=(delta*a['step'][None,held,None]).sum(-1)
    for name,subset,expect in [('one',single[held],1),('half',~single[held],.5)]:
        result[name]=response[0,subset].mean(0)
        result[name+'_err']=np.abs(response[0,subset]-expect).mean(0)
    result['unused']=np.abs(response[1]).mean(0)
    result['winner']=(a['weights'][held&single,0].argmax(1)==a['votes'][held&single,0]).mean()
    result['losses']=(error[held,0]>error[held,LOCAL]).sum()
    return result


def summarize(t,d):
    records=[metrics(load(s,t,d)) for s in SEEDS]
    x={k:np.stack([a[k] for a in records]) for k in records[0]}
    boot=np.random.default_rng(820).integers(20,size=(20000,20))
    def ci(a):
        return [a.mean(),*np.quantile(a[boot].mean(1),[.025,.975])]
    m={k:v.mean(0).tolist() for k,v in x.items()}
    gaps={name:ci(x['held'][:,0]-x['held'][:,i]) for i,name in enumerate(METHODS) if i}
    split=ci(x['split'][:,0]-x['split'][:,1])
    lost=np.array(SEEDS)[x['held'][:,0]<=0].tolist()
    gates=dict(savings=m['held'][0]>=.60,wins=len(lost)<=4,
               tensor=gaps['tensor'][0]>=-.10,first=m['held'][2]>=.40,
               split=split[0]>=.10,one=m['one_err'][0]<.15,half=m['half_err'][0]<.15,
               unused=m['unused'][0]<.10,**{k:gaps[k][1]>0 for k in ('direct','recall','displaced','value')})
    return dict(mean=m,gaps=gaps,split=split,failed=lost,passed=all(gates.values()),
                gates={k:bool(v) for k,v in gates.items()},seeds=x['held'].tolist())


if __name__=='__main__':
    results={}
    for t,d in KEYS:
        r=results[t+'_'+d]=summarize(t,d)
        print(t,d,r['gates'],r['failed'])
        for k,m in r['mean'].items():
            print(k,np.round(m,3))
        print('weighted minus tensor',r['gaps']['tensor'],'split gain',r['split'])
    (BASE/'summary.json').write_text(json.dumps(dict(models=METHODS,results=results),indent=2)+'\n')
