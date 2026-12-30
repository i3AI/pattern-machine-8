"""Report scores at pre-transition predictions, never after observing the endpoint."""
import json
import numpy as np
from run import BASE,WORLDS,SEEDS,METHODS,LENGTH,BLOCKS,TOTAL,PROBE,path

WINDOWS=('whole','changes','late A','late B','first A','first B','both returns','contradicted','following')


def load(seed,d):
    with np.load(path(seed,d)) as f:
        return dict(f)


def windows(a):
    start=a['starts']
    ends=start[:,-1]-1
    late=np.arange(TOTAL)%LENGTH>=LENGTH-16
    A=(np.arange(TOTAL)//LENGTH)%2==0
    return [np.arange(len(a['pred'])),start.ravel()[1:]-1,ends[late&A],ends[late&~A],
            ends[PROBE[::2]],ends[PROBE[1::2]],ends[PROBE],ends[a['odd']],
            ends[np.flatnonzero(a['odd']&~np.roll(a['odd'],-1))+1]]


def score(a):
    err=((a['pred']-a['x'][1:,None])**2).mean(2)
    rows=windows(a)
    loss=np.stack([err[k].mean(0) for k in rows])
    saved=1-loss/loss[:,[-1]]
    # The fixed reader is defined only after 2,048 outcomes.
    for i,t in enumerate(rows):
        if t.min()<2048:
            saved[i,7]=loss[i,7]=np.nan
    forecasts=a['pred'][rows[6],0]
    sep=a['clean'][PROBE,-1]-a['alternate'][PROBE,-1]
    direction=((forecasts-a['cf'])*sep).sum(1)>0
    source=np.full(len(err),-1)
    source[a['due']]=a['source'][a['positions']]
    prior=source[rows[4]]
    before=a['starts'][PROBE[::2]-LENGTH,0]
    # source dates the query, while the following arrival dates its resolved write.
    last_write=np.where(prior>=0,a['times'][np.searchsorted(a['times'],prior)+1],-1)
    retained=(last_write>=0)&(last_write<before)
    valid=a['starts'].ravel()
    true=valid[valid>=65]
    tp=np.intersect1d(true,a['times'])
    charges=np.r_[len(a['x']),len(a['times']),len(a['due']),len(tp)/len(true),
                  len(tp)/len(a['times']),len(np.intersect1d(a['due'],valid-1))/len(valid[1:]),
                  a['comparisons'],a['direct_cost']]
    return dict(loss=loss,saved=saved,direction=direction,retained=retained,
                prior=prior,last_write=last_write,counts=np.array([len(x) for x in rows]),charges=charges)


def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return list(map(clean,x))
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def summarize(d):
    rows=[score(load(s,d)) for s in SEEDS]
    x={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    mean={k:v.mean(0) for k,v in x.items()}
    s=x['saved']
    idx=np.random.default_rng(825).integers(20,size=(20000,20))
    def ci(y):
        return [y.mean(),*np.quantile(y[idx].mean(1),[.025,.975])]
    diffs={name:ci(s[:,4,0]-s[:,4,j]) for j,name in enumerate(METHODS) if j}
    diffs['whole local']=ci(s[:,0,0]-s[:,0,1])
    diffs['whole direct']=ci(s[:,0,0]-s[:,0,3])
    wins=s[:,4,0]>0
    m=mean['saved']
    gates=dict(first=m[4,0]>=.30,lateA=m[2,0]>=.30,lateB=m[3,0]>=.30,positive=wins.sum()>=16,
               old=m[4,7]>=.20,paired=mean['direction'].mean()>=.75,memory=mean['retained'].mean()>=.50,
               following=m[8,0]>=.20)
    for control in ['local','late','recent','direct','whole local']:
        gates[control]=diffs[control][1]>0
    return clean(dict(means=mean,rows=x,diffs=diffs,gates={k:bool(v) for k,v in gates.items()},
                      passed=all(gates.values()),wins=int(wins.sum()),failed=np.array(SEEDS)[~wins]))


if __name__=='__main__':
    data={d:summarize(d) for d in WORLDS}
    for d,r in data.items():
        print(d,r['passed'],r['gates'],r['failed'])
        m=r['means']
        for key,row in zip(WINDOWS,m['saved']):print(key,np.round(np.array(row,float),3))
        print('paired',np.round(m['direction'],2),'memory',m['retained'],'cost',np.round(m['charges'],4))
        for name,v in r['diffs'].items():print(name,np.round(v,4))
    (BASE/'summary.json').write_text(json.dumps(dict(methods=METHODS,windows=WINDOWS,results=data),indent=2,allow_nan=False)+'\n')
