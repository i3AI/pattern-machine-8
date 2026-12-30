"""First and second rules are always indexed by experience order."""
import json
import numpy as np
from itertools import product
from run import BASE,WORLDS,CASES,ORDERS,SEEDS,METHODS,N,K,world,path

LABELS=['Late first','Late second','First rule','Second rule','Joint','Timed first','Timed second','All ticks']
CELLS=list(product(WORLDS,CASES,ORDERS))
WINDOWS=[slice(N-192,N),slice(2*N-192,2*N),slice(2*N,2*N+K),slice(2*N+K,None)]


def load(s,d,c,o):
    with np.load(path(s,d,c,o)) as z:
        return {**world(s,d,c,o),**dict(z)}


def score(a):
    idx=a['query']
    assert idx[N-192:].min()>=12000
    x=a['x']
    times=a['stop']
    target=x[times]-x[times-1]
    errors=((a['forecast']-target[:,None])**2).mean(2)
    loss=[errors[w].mean(0) for w in WINDOWS]
    timed=a['forecast'][-2*K:]*a['probe_gain'][:,:,None]
    loss.append(np.full(len(METHODS),np.nan))
    e=((timed-target[-2*K:,None])**2).mean(2)
    loss.extend((e[:K].mean(0),e[K:].mean(0)))
    n=a['starts'][2*N]
    step=np.diff(x[:n],axis=0)
    due=a['due']
    changes=a['content'][a['pos']]*a['gains'][due//128,:,None]
    el=((changes-step[due,None])**2).sum((0,2))
    loss.append((el+(step**2).sum()-(step[due]**2).sum())/step.size)
    loss=np.stack(loss)
    loss[-1,6]=np.nan
    savings=1-loss/loss[:,[-1]]
    savings[4]=np.minimum(savings[2],savings[3])
    base=a['bounds'][0]
    meta=a['meta'][:base]
    # A match at the opening's final return to zero is scored after the fact.
    t=a['times']
    cue=np.r_[0,a['durations'].cumsum()][np.cumsum(np.r_[0,10+2*a['loops'][:-1]])+4]
    j=np.searchsorted(t,cue)
    hit=(t[j]==cue)&a['meta'][j,3].astype(bool)&(idx-j>=5)&(idx-j<=10)
    # Also require that the address remained assigned.
    for k in range(1,11):
        b=(j+k).clip(max=len(t)-1)
        hit&=~((b<=idx)&(a['meta'][b,2]==a['meta'][j,2])&(a['meta'][b,3]==0))
    cost=[n-1,base,len(due),*meta[:,:2].sum(0),*meta[:,4:].mean(0),
          *[hit[w].mean() for w in WINDOWS],*[(a['meta'][idx[w],3]).mean() for w in WINDOWS]]
    return dict(loss=loss,saved=savings,cost=np.array(cost))


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def summarize(*cell):
    rows=[score(load(s,*cell)) for s in SEEDS]
    arr={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    avg={k:v.mean(0) for k,v in arr.items()}
    m=avg['saved']
    v=arr['saved']
    idx=np.random.default_rng(827).integers(20,size=(20000,20))
    def ci(y):
        return [float(y.mean()),*np.quantile(y[idx].mean(1),[.025,.975]).tolist()]
    diff={name:ci(v[:,4,0]-v[:,4,k]) for k,name in enumerate(METHODS) if k}
    diff['Ticks']=ci(v[:,7,0]-v[:,7,5])
    win=v[:,4,0]>0
    gates=dict(joint=m[4,0]>=.30,positive=win.sum()>=16,old=m[2,6]>=.2,
               late1=m[0,0]>=.3,late2=m[1,0]>=.3,whole=diff['Ticks'][0]>=-.01)
    for k in ['Slots','Local','Fixed','Broken','Long']:
        gates[k]=diff[k][1]>0
    return clean(dict(rows=arr,mean=avg,gains=diff,failed=np.array(SEEDS)[~win],
                      gates={k:bool(w) for k,w in gates.items()},passed=all(bool(w) for w in gates.values()),
                      overlap=bool(diff['Whole'][1]>0),bounds=[ci(v[:,k,0]) for k in range(len(m))]))


if __name__=='__main__':
    result={}
    for cell in CELLS:
        r=summarize(*cell)
        key=' '.join(cell)
        result[key]=r
        print(key,r['passed'],[k for k,v in r['gates'].items() if not v],r['failed'])
        print('Parts',np.round(np.array(r['mean']['saved'],float)[:,0]*100,1))
        print('Joint',np.round(np.array(r['mean']['saved'][4])*100,1))
        print('Whole, Slots',np.round(np.array([r['gains'][k] for k in ('Whole','Slots')])*100,1))
    (BASE/'summary.json').write_text(json.dumps(dict(methods=METHODS,windows=LABELS,results=result),indent=2,allow_nan=False)+'\n')
