"""Compute content and actual one-tick error separately on the same true endings."""
import json
import numpy as np
from run import BASE,SEEDS,WORLDS,N,RETURN,METHODS,path
from pm8.trace import FREEZE

LABELS=['Late A','New before B','Late B','New after B','Immediate','Familiar return','Recovery','Timed before','Timed after','All ticks']
WINDOWS=[slice(N-192,N),slice(N,N+8),slice(RETURN-192,RETURN),slice(RETURN,RETURN+8),
         slice(RETURN,RETURN+1),slice(RETURN+8,RETURN+56),slice(RETURN+56,None)]


def load(seed,d):
    with np.load(path(seed,d)) as b:
        return dict(b)


def endings(a):
    b=np.r_[0,a['durations'].cumsum()]
    ends=b[np.r_[a['begins'][1:],len(b)-1]-1]-1
    i=np.searchsorted(a['times'],ends,side='right')-1
    return ends,i


def score(a):
    t,i=endings(a)
    assert i[N-192]>=FREEZE
    delta=np.diff(a['x'],axis=0)
    forecast=a['content'][i.clip(min=0)]
    forecast[i<0]=0  # No forecast until the detector is active.
    content=((forecast-delta[t,None])**2).mean(2)
    losses=[content[w].mean(0) for w in WINDOWS]
    due=a['due']
    offer=a['content'][a['pos']]*a['gains'][due//128,:,None]
    error=np.repeat((delta**2).mean(1)[:,None],len(METHODS),axis=1)
    error[due]=((offer-delta[due,None])**2).mean(2)
    losses.extend([error[t[w]].mean(0) for w in [WINDOWS[1],WINDOWS[3]]])
    losses.append(error.mean(0))
    losses=np.stack(losses)
    losses[-1,3]=np.nan
    counts=[len(t[w]) for w in WINDOWS]+[8,8,len(delta)]
    cost=[len(a['times']),len(due),*a['cost'],(a['trace']>=0).sum(),
          np.isin(t[WINDOWS[3]],due).sum(),a['times'][FREEZE]]
    return dict(loss=losses,saved=1-losses/losses[:,[-1]],counts=np.array(counts),cost=np.array(cost))


def clean(o):
    if isinstance(o,dict):return {k:clean(v) for k,v in o.items()}
    if isinstance(o,np.ndarray):return clean(o.tolist())
    if isinstance(o,list):return [clean(v) for v in o]
    if isinstance(o,float) and not np.isfinite(o):return None
    return o


def summarize(d):
    rows=[score(load(s,d)) for s in SEEDS]
    values={k:np.stack([v[k] for v in rows]) for k in rows[0]}
    means={k:v.mean(0) for k,v in values.items()}
    m=means['saved']
    s=values['saved']
    ids=np.random.default_rng(826).integers(20,size=(20000,20))
    def interval(x):
        return [x.mean().item(),*np.quantile(x[ids].mean(1),[.025,.975]).tolist()]
    gains={METHODS[k]:interval(s[:,3,0]-s[:,3,k]) for k in range(1,9)}
    gains['All ticks']=interval(s[:,9,0]-s[:,9,1])
    good=s[:,3,0]>0
    gates={LABELS[j]:bool(m[j,0]>=.30) for j in [0,1,2,3,5]}
    gates.update(positive=bool(good.sum()>=16),immediate=bool(m[4,0]>0),
                 old=bool(m[3,3]>=.20),whole=bool(gains['All ticks'][0]>=-.01))
    for k in [1,2,4,5,6,7]:
        gates[METHODS[k]]=bool(gains[METHODS[k]][1]>0)
    return clean(dict(rows=values,means=means,gains=gains,gates=gates,passed=all(gates.values()),
                      wins=int(good.sum()),failed=np.array(SEEDS)[~good],
                      bounds=[interval(s[:,j,0]) for j in range(len(LABELS))]))


if __name__=='__main__':
    data={d:summarize(d) for d in WORLDS}
    for d,r in data.items():
        print(d,r['gates'],r['failed'],r['means']['cost'])
        for k,v in zip(LABELS,r['means']['saved']):
            print(k,np.round(100*np.array(v,float),2))
        for k,v in r['gains'].items():
            print(k,np.round(np.array(v)*100,2))
    (BASE/'summary.json').write_text(json.dumps(dict(labels=LABELS,methods=METHODS,results=data),indent=2,allow_nan=False)+'\n')
