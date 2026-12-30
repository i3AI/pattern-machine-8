"""Post hoc decomposition at the same original listener, with no new fits."""
import json
import numpy as np
from score import load
from run import BASE,CUT,DOMAINS,SEEDS,LOCAL


def effects(r):
    a=r['at']
    t=r['probes'][:,2:4]
    k=np.searchsorted(a,t)
    assert (a[k]==t).all()
    y=r['y'][:,t-CUT]
    proposals=r['age'][0,k[:,0]]==1
    resolved=r['chosen'][:,k]
    original=r['scored'][:,:,:,1]
    both=r['scored'][:,:,:,-1]
    late=np.where(resolved[:,:,:,None],both,original)
    baseline=((y-r['scored'][:,:,:,LOCAL])**2).sum(-1)
    diff=((y-original)**2-(y-late)**2).sum(-1)
    result=dict(gain=diff.sum((1,2))/baseline.sum((1,2)),
                step=diff.sum(1)/baseline.sum(1))
    err=((y[0,:,:,None]-r['scored'][0])**2).sum(-1)
    for name,mask in [('proposed',proposals),('unproposed',~proposals)]:
        result[name]=err[mask].sum((0,1))
    return result


def summary(d):
    records=[effects(load(s,d)) for s in SEEDS]
    gain=np.array([x['gain'] for x in records])
    boot=np.random.default_rng(818).integers(20,size=(20000,20))
    avg=gain.mean(1)
    out=dict(cases=gain.mean(0).tolist(),steps=np.mean([x['step'] for x in records],0).tolist(),
             primary=[avg.mean(),*np.quantile(avg[boot].mean(1),[.025,.975])])
    for k in ('proposed','unproposed'):
        pooled=np.sum([x[k] for x in records],0)
        out[k]=(1-pooled/pooled[LOCAL]).tolist()
    return out


if __name__=='__main__':
    report={d:summary(d) for d in DOMAINS}
    print(report)
    (BASE/'diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
