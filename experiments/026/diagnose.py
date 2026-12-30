"""Post hoc replay under recency eviction with the same capacity and stream."""
import json,sys
import numpy as np
from pm8.trace import feedback,CAP,schedule
from pm8.stream import code,keys
from run import BASE,SEEDS,WORLDS
from score import WINDOWS,load,endings,score,clean


def replay(a,s):
    t=a['times']
    samples=a['x'][t]
    change=code(np.diff(samples,axis=0))/4
    bank=np.zeros((CAP,4*samples.shape[1]),np.int16)
    last=np.full(CAP,-1)
    support=np.zeros(CAP,int)
    mean=np.zeros((CAP,samples.shape[1]))
    reply=np.zeros_like(samples)
    addr=np.empty(len(t),np.int16)
    source=np.full(len(t),-1,np.int32)
    n=0
    for i,key in enumerate(keys(samples,np.arange(len(t)),1)):
        if i:
            support[j]=min(16,support[j]+1)
            mean[j]+=(change[i-1]-mean[j])/support[j]
            last[j]=t[i-1]
        if n:
            delta=bank[:n]-key
            sq=np.einsum('ij,ij->i',delta,delta,dtype=np.int32)
            j=sq.argmin()
        if n and sq[j]<=25:
            reply[i]=mean[j]
            source[i]=last[j]
        else:
            j=last.argmin()
            n=min(CAP,n+1)
            support[j]=0
            bank[j]=key
        addr[i]=j
    result=feedback(samples,code(reply)/4,addr,source,s)
    result.update(source=source,slots=addr,**schedule(a['x'],t,result['content']))
    return result


def coverage(a):
    # Use the generated event time only to evaluate membership after the fact.
    times=a['times']
    tick=np.r_[0,a['durations'].cumsum()][a['begins']+4]
    index=times.searchsorted(tick)
    _,target=endings(a)
    seen=(times[index]==tick)&(a['source'][index]>=0)
    available=((target-index>=5)&(target-index<=10)&
               (a['trace'][target.clip(min=0)]==a['slots'][index,None]).any(1))
    return seen & available


def file(s,d):
    return BASE/'diagnostics'/f'{s}_{d}.npz'


def measure(a,s):
    new=replay(a,s)
    b={**a,**new}
    return dict(hit=coverage(a),changed=coverage(b),forecast=b['content'][:,0],
                slots=b['slots'],source=b['source'],trace=b['trace'],gain=b['gains'][:,0],
                saved=score(b)['saved'][:,0])


def summarize(d):
    rows=[]
    for s in SEEDS:
        with np.load(file(s,d)) as r:
            rows.append([[r[k][w].mean() for w in WINDOWS] for k in ('hit','changed')])
    arr=np.array(rows)
    y=np.stack([np.load(file(s,d))['saved'] for s in SEEDS])
    base=json.loads((BASE/'summary.json').read_text())['results'][d]
    diff=y-np.array(base['rows']['saved'],float)[:,:,0]
    idx=np.random.default_rng(826).integers(20,size=(20000,20))
    return clean(dict(coverage=arr,mean=arr.mean(0),saved=y,average=y.mean(0),
                      delta=diff.mean(0),ci=np.quantile(diff[idx].mean(1),[.025,.975],axis=0).T))


if __name__=='__main__':
    if len(sys.argv)>1:
        s=int(sys.argv[1])
        for d in WORLDS:
            np.savez_compressed(file(s,d),**measure(load(s,d),s))
    else:
        data={d:summarize(d) for d in WORLDS}
        for d,r in data.items():
            print(d,np.round(np.c_[np.array(r['mean']).T,r['average'][:7],r['delta'][:7],r['ci'][:7]],4))
        (BASE/'diagnostic.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
