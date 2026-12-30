"""Registered contrasts. Readers are masked only before creation."""
import json
import numpy as np
from run import BASE, METHODS, DOMAINS, SEEDS, N, B, AGES, TEST, world, path

PHASES=[(15,16),(19,20),(27,28),(31,32)]
LABELS=['Loud','Quiet','Remapped','Loud again','Transfer ×1','Transfer ×1.75']


def load(seed,d):
    with np.load(path(seed,d)) as a:
        return dict(a)


def evaluate(p,s,index,eligible):
    # (method, forecast, generation, channel)
    y=s['y'][index]
    truth=s['truth'][index]
    inf=s['informed'][index]
    p=np.concatenate([p,np.broadcast_to(inf[:,None],(1,len(y),4,y.shape[-1]))])
    saved=1-((p-y[:,None])**2).sum((1,3))/(y*y).sum()
    slope=(p*truth[:,None]).sum((1,3))/(truth*truth).sum()
    saved[:,eligible:]=np.nan
    slope[:,eligible:]=np.nan
    return saved,slope


def measure(a,w):
    def blocks(lo,hi):
        ids=(B*np.arange(lo-1,hi)[:,None]+TEST).ravel()
        p=a['pred'].reshape(len(METHODS),N*B,4,-1)[:,ids]
        return evaluate(p,w['train'],ids,1+sum(k<lo for k in AGES))
    phases=[blocks(*pair) for pair in PHASES]
    phases.extend(evaluate(p,s,TEST,4) for p,s in zip(a['transfer'].transpose(1,0,2,3,4),w['test']))
    saved,slope=map(np.stack,zip(*phases))
    trace,trend=map(np.stack,zip(*(blocks(i,i) for i in range(1,N+1))))
    y=w['test'][1]['truth'][5:]-w['test'][0]['truth'][5:]
    pred=a['transfer'][:,1].astype(float)-a['transfer'][:,0]
    change=np.sqrt(((pred-y[:,None])**2).sum((1,3))/(y*y).sum())
    i=w['first']
    p=a['pred'][:,12,i,0]
    twin=np.stack([((p-y)**2).mean(1) for y in (w['train']['y'][B*12+i],w['twin'][i])])
    return dict(saved=saved,slope=slope,trace=trace,trend=trend,change=change,
                pooled=blocks(7,32)[0],twin=twin,stats=a['stats'],gain=a['gain'])


def clean(obj):
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj,list):
        return list(map(clean,obj))
    if isinstance(obj,float) and not np.isfinite(obj):
        return None
    return obj


def summarize(d):
    rows=[measure(load(s,d),world(s,d)) for s in SEEDS]
    raw={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    means={k:v.mean(0) for k,v in raw.items()}
    comparisons={}
    boot=np.random.default_rng(822).integers(20,size=(20000,20))
    def ci(x):
        return [x.mean(),*np.quantile(x[boot].mean(1),[.025,.975])]
    for m,name in enumerate(METHODS):
        s=raw['saved']
        p=raw['pooled']
        wins=(s[:,-1,m].min(1)>0)
        diff=dict(activity=ci((s[:,:2,m,2]-s[:,:2,2,2]).mean(1)),
                  freeze=ci(s[:,2,m,2]-s[:,2,4,2]),
                  free=ci(p[:,m,1]-p[:,3,1]),live=ci(p[:,m,0]-p[:,3,0]))
        sl=means['slope'][:,m][:,[0,2]]
        gates=dict(live=means['saved'][:,m,0].min()>=.65,
                   old=np.nanmin(means['saved'][:,m,1:])>=.30,
                   wins=wins.sum()>=16,slope=((sl>=.75)&(sl<=1.25)).all(),
                   change=means['change'][m,[0,2]].max()<.5,
                   activity=diff['activity'][1]>0,freeze=diff['freeze'][1]>0,
                   free=diff['free'][1]>0,cost=diff['live'][0]>=-.05)
        comparisons[name]=dict(gates={k:bool(v) for k,v in gates.items()},passed=all(gates.values()),
                               failed=np.array(SEEDS)[~wins],wins=int(wins.sum()),diff=diff)
    return clean(dict(means=means,comparisons=comparisons,seeds=raw['saved'],
                      pooled=raw['pooled'],slopes=raw['slope'],changes=raw['change']))


if __name__=='__main__':
    result={d:summarize(d) for d in DOMAINS}
    for d,r in result.items():
        print(d)
        for i,(n,c) in enumerate(r['comparisons'].items()):
            print(n,c['wins'],[k for k,v in c['gates'].items() if not v])
            print('savings',np.round(np.array(r['means']['saved'],float)[:,i],3).T)
            print('slope',np.round(np.array(r['means']['slope'],float)[:,i,2],3),
                  'change',np.round(r['means']['change'][i],3))
            if i<2: print(np.round(list(c['diff'].values()),3))
    (BASE/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
