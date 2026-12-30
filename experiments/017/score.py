import json
import numpy as np
from run import SEEDS,DOMAINS,SPEEDS,MODELS,BASE,B,filename

LOCAL=MODELS.index('local')
TIMING=MODELS.index('timing')
WINDOWS={'familiar':(0,2),'first':(2,3),'later':(3,5),'all':(2,5)}


def load(seed,d,speed):
    with np.load(filename(seed,d,speed)) as src:
        return dict(src)


def metrics(r):
    stats={}
    for name,(a,b) in WINDOWS.items():
        window=slice(a*B,b*B)
        y=r['y'][window]
        e=r['onset'][window]
        p=r['pulses'][window]
        losses=r['loss'][7+a:7+b].sum(0)
        stats[name]=1-losses/losses[LOCAL]
        stats[name+'_rate']=p.mean(0)
        if name=='first':
            err=((r['pred'][window].astype(float)-y[:,None])**2).mean(-1)
            for subset,mask in [('onset',e),('quiet',~e),('missed',e&~p[:,0]),('detected',e&p[:,0])]:
                totals=err[mask].sum(0)
                stats[subset]=1-totals/max(totals[LOCAL],1e-12)
                stats[subset+'_n']=mask.sum()
            stats['mse']=losses/len(y)
            stats['recall']=p[e].mean(0)
            stats['precision']=p[e].sum(0)/p.sum(0)
            stats['false']=(~e[:,None]&p).sum(0)
            repeat=(r['state'][window]==r['state'][2*B-1:3*B-1]).all(1)
            stats['hidden']=(repeat&e).sum()
            stats['hidden_misses']=(repeat&e&~p[:,0]).sum()
    return stats


def summarize(d,speed):
    items=[metrics(load(s,d,speed)) for s in SEEDS]
    x={k:np.array([m[k] for m in items]) for k in items[0]}
    boot=np.random.default_rng(817).integers(20,size=(20000,20))
    def interval(a):
        return [a.mean(),*np.quantile(a[boot].mean(1),[.025,.975])]
    first=x['first']
    margins={k:interval(first[:,0]-first[:,j]) for j,k in enumerate(MODELS[1:-1],1)}
    wins=first[:,0]>first[:,TIMING]
    later=interval(x['later'][:,0]-x['later'][:,TIMING])
    frozen=interval(x['all'][:,-1]-x['all'][:,TIMING])
    mean={k:v.mean(0).tolist() for k,v in x.items()}
    gates=dict(savings=mean['first'][0]>=.10,wins=wins.sum()>=16,
               quiet=mean['quiet'][0]>=-.03,traffic=mean['first_rate'][0]<.4,
               later=later[0]>0,frozen=frozen[0]>0,
               **{k:margins[k][1]>0 for k in ['raw','fixed','dense','timing','late']})
    return dict(mean=mean,margins=margins,later=later,frozen=frozen,
                failures=np.array(SEEDS)[~wins].tolist(),passed=all(gates.values()),
                gates={k:bool(v) for k,v in gates.items()},
                per_seed={s:dict(first=first[i].tolist(),rate=x['first_rate'][i].tolist())
                          for i,s in enumerate(SEEDS)})


if __name__=='__main__':
    results={}
    for d in DOMAINS:
        results[d]={}
        for v in SPEEDS:
            r=results[d][v]=summarize(d,v)
            print(d,v,r['gates'],r['failures'])
            for k,a in r['mean'].items():
                if k not in ['familiar_rate','later_rate','all_rate','missed','detected']:
                    print(k,np.round(a,4))
            print('Timing gap, later, frozen',r['margins']['timing'],r['later'],r['frozen'])
    (BASE/'summary.json').write_text(json.dumps(dict(models=MODELS,results=results),indent=2)+'\n')
