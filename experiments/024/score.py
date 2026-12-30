"""Scores at the decision, the first affected response and later recovery."""
import json
import numpy as np
from run import BASE,SEEDS,DOMAINS,TESTS,METHODS,SIZE,N,B,CUT,path

PERIODS=('all','switch','first','early','settled','start','steady','pre','onset','reversed','late','return','restored')
NAMES=('All','At switch','First affected','First 12','Settled','First 96','After 96','Before reversal','Onset','Reversed','Late reversal','Return','Restored')


def load(seed,d):
    with np.load(path(seed,d)) as z:
        return dict(z)


def masks(a):
    i=np.arange(SIZE)
    switch=np.r_[False,np.diff(a['test_truth'])!=0]&(i>=5)
    latest=np.maximum.accumulate(np.where(switch,i,-1))
    since=np.where(latest<0,-1,i-latest)
    affected=(since>=0)&(a['test_age'].astype(int)<=since)
    first=np.zeros(SIZE,bool)
    first[np.flatnonzero(affected)[np.unique(latest[affected],return_index=True)[1]]]=True
    return dict(all=i>=5,switch=switch,first=first,early=(since>=0)&(since<12),settled=since>=12,
                start=(i>=5)&(i<96),steady=i>=96,pre=(i>=5)&(i<1024),
                onset=(i>=1024)&(i<1120),reversed=(i>=1024)&(i<3072),late=(i>=1120)&(i<3072),
                **{'return':(i>=3072)&(i<3168)},restored=i>=3168)


def measure(a,case,where):
    prefix='train_' if case is None else 'test_'
    def pick(k):
        z=a[prefix+k]
        return (z if case is None else z[case])[where]
    y=a[prefix+'target'][where]
    err=pick('pred').astype(float)-y[:,None]
    saved=1-(err*err).sum((0,2))/(y*y).sum()
    if case is None and np.flatnonzero(where)[0]<12*B:
        saved[8:10]=np.nan
    exact=(pick('phase')==a[prefix+'truth'][where,None]).mean(0)
    return np.r_[len(y),saved,exact,pick('gates').mean(0)]


def score(a):
    mask=masks(a)
    i=np.arange(CUT)
    trace=[measure(a,None,(i>=5)&(i//B==b)) for b in range(N)]
    scores=[[measure(a,j,w) for w in mask.values()] for j in range(len(TESTS))]
    return np.array(trace),np.array(scores)


def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return list(map(clean,x))
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def summarize(d):
    trace,raw=map(np.stack,zip(*(score(load(seed,d)) for seed in SEEDS)))
    idx=np.random.default_rng(824).integers(20,size=(20000,20))
    def ci(x):
        return [x.mean(),*np.quantile(x[idx].mean(1),[.025,.975])]
    mean=raw.mean(0)
    full,sw,first=mean[0,:3]
    diff={name:ci(raw[:,0,2,1]-raw[:,0,2,j+1]) for j,name in enumerate(METHODS) if j}
    diff['old change']=ci(raw[:,0,2,9]-raw[:,0,2,10])
    diff['whole direct']=ci(raw[:,0,0,1]-raw[:,0,0,6])
    diff['whole compass']=ci(raw[:,0,0,1]-raw[:,0,0,8])
    wins=raw[:,0,2,1]>raw[:,0,2,2]
    disruption=[]
    for j,k in [(1,5),(1,6),(2,8),(2,9),(2,10),(2,11),(2,12)]:
        disruption.append([ci(raw[:,j,k,m]-raw[:,j,k,2]) for m in [1,3,6,8]])
    harms=np.array(disruption)[[1,4,3],:,0]
    gates=dict(phase=sw[13]>=.70,first=first[1]>=.50,overall=full[1]>=.70,wins=wins.sum()>=16,
               old=first[9]-first[10]>=.20,retained=full[9]>=.50,independent=harms[0,0]>=-.05,
               reversed_late=harms[1,0]>=-.05,reversed=harms[2,0]>=-.15)
    for key in ['search','instant','guarded direct']:
        gates[key]=diff[key][1]>0
    simpler=first[1]-first[6]<=.03 and full[1]-full[6]<=.03 and (harms[:,2]>=harms[:,0]).all()
    return clean(dict(passed=all(gates.values()),gates={k:bool(v) for k,v in gates.items()},
                      simpler=bool(simpler),wins=int(wins.sum()),failed=np.array(SEEDS)[~wins],
                      means=mean,trace=trace.mean(0),diff=diff,disruption=disruption,seeds=raw))


if __name__=='__main__':
    rows={d:summarize(d) for d in DOMAINS}
    for d,r in rows.items():
        print(d,r['passed'],r['gates'],r['wins'],r['failed'])
        for label,s in zip(PERIODS[:5],r['means'][0][:5]):
            print(label,round(s[0],1),np.round(s[1:12],3),'acc, use',np.round(s[13:],3))
        print('disruption',np.round(np.array(r['disruption'])[:,:,0],3))
        print('comparisons',np.round(list(r['diff'].values()),3))
    (BASE/'summary.json').write_text(json.dumps(dict(methods=METHODS,periods=PERIODS,conditions=TESTS,results=rows),
                                               allow_nan=False,indent=2)+'\n')
