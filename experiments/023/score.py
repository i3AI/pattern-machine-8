"""Separate phase selection, forecast savings and tracking of switches."""
import json
import numpy as np
from run import BASE,DOMAINS,SEEDS,METHODS,B,CUT,SIZE,path

PHASES=('early','late','whole','retention','transfer','first12','settled')


def load(seed,d):
    with np.load(path(seed,d)) as f:
        return dict(f)


def age(phase):
    i=np.arange(len(phase))
    last=np.maximum.accumulate(np.where(np.r_[False,phase[1:]!=phase[:-1]],i,-1))
    return np.where(last<0,-1,i-last)


def score(a):
    def interval(label,mask):
        y=a[label+'_target'][mask]
        p=a[label+'_pred'][mask].astype(float)
        saved=1-((p-y[:,None])**2).sum((0,2))/(y*y).sum()
        if label=='train' and np.flatnonzero(mask)[0]<12*B:
            saved[7]=np.nan
        f=a[label+'_phase'][mask].astype(int)
        t=a[label+'_truth'][mask,None].astype(int)
        acc=(t==f).mean(0)
        error=np.abs(t-f).mean(0)
        use=np.bincount(f[:,0],minlength=6)/len(f)
        return np.r_[len(y),saved,acc,error,use]
    tr=np.arange(CUT)
    te=np.arange(SIZE)
    since=age(a['test_truth'])
    sets=[interval('train',mask) for mask in ((tr>=5)&(tr<4*B),tr>=20*B,tr>=5,tr>=12*B)]
    sets.extend(interval('test',mask) for mask in (te>=5,(te>=5)&(since>=0)&(since<12),(te>=5)&(since>=12)))
    blocks=[interval('train',(tr>=5)&(tr//B==i)) for i in range(24)]
    recovery=[interval('test',(te>=5)&(since==j)) for j in range(25)]
    jump=since==0
    before=np.r_[False,np.diff(a['test_phase'][:,0])!=0]
    return dict(phases=np.stack(sets),blocks=np.stack(blocks),recovery=np.stack(recovery),
                switches=jump.sum(),changes=before.sum(),false_changes=(before&~jump).sum())


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def summarize(d):
    data=[score(load(s,d)) for s in SEEDS]
    x={k:np.stack([r[k] for r in data]) for k in data[0]}
    means={k:v.mean(0) for k,v in x.items()}
    test=x['phases'][:,4]
    win=test[:,1]>0
    idx=np.random.default_rng(823).integers(20,size=(20000,20))
    def ci(v):
        return [v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])]
    gaps={name:ci(test[:,1]-test[:,j+1]) for j,name in enumerate(METHODS) if j}
    late,_,_,v,_,settled=means['phases'][1:]
    gates=dict(saving=v[1]>=.5,wins=win.sum()>=16,relative=v[1]>=.60*v[4],
               phase=v[11]>=.60,settled=settled[11]>=.80,old=v[8]>=.30,
               late_saving=late[1]>=.50,late_phase=late[11]>=.60)
    for name in ('rotated','random','flat','shared flat'):
        gates[name]=gaps[name][1]>0
    return clean(dict(means=means,phases=x['phases'],switches=x['switches'],gaps=gaps,
                      passed=all(gates.values()),gates={k:bool(v) for k,v in gates.items()},
                      clock_ok=bool(v[4]>=.60),soft_close=bool(gaps['soft'][0]<=.03),
                      failed=np.array(SEEDS)[~win],wins=int(win.sum())))


if __name__=='__main__':
    report={d:summarize(d) for d in DOMAINS}
    for d,r in report.items():
        print(d,r['gates'],r['wins'],r['failed'])
        for name,v in zip(PHASES,r['means']['phases']):
            print(name,round(v[0]),np.round(np.array(v[1:15],float),3))
        print(np.round(list(r['gaps'].values()),3))
        print('switches',r['means']['switches'],r['means']['changes'],r['means']['false_changes'])
    (BASE/'summary.json').write_text(json.dumps(dict(methods=METHODS,phases=PHASES,results=report),indent=2,allow_nan=False)+'\n')
