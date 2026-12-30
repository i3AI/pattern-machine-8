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
    log=a['log'][:base]
    branch=a['state'][-2*K:]
    # Distances are measured in detected events, never in generator sequences.
    onset=np.searchsorted(a['times'],a['starts'][N])
    alarm=int(log[-1,2])
    right=(branch[:,7]==np.repeat([0,1],K))
    use=branch[:,6]>0
    cost=[n-1,base,len(due),log[:,15].sum(),log[:,16].mean(),int(alarm>0),
          alarm,alarm-onset if alarm else np.nan,log[-1,13],log[-1,14],use.mean(),right.mean(),
          *[use[w].mean() for w in [slice(0,K),slice(K,None)]],
          log[:,6].mean(),log[:,13].max(),np.mean(log[:,2]>0),onset]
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
    avg['cost'][7]=np.nanmean(arr['cost'][:,7]) if np.isfinite(arr['cost'][:,7]).any() else np.nan
    m=avg['saved']
    v=arr['saved']
    idx=np.random.default_rng(828).integers(20,size=(20000,20))
    def ci(y):
        return [float(y.mean()),*np.quantile(y[idx].mean(1),[.025,.975]).tolist()]
    diff={name:ci(v[:,4,0]-v[:,4,k]) for k,name in enumerate(METHODS) if k}
    diff['Ticks']=ci(v[:,7,0]-v[:,7,1])
    win=v[:,4,0]>0
    gates=dict(ticks=diff['Ticks'][0]>=-.01)
    if cell[1]=='conflict':
        gates.update(joint=m[4,0]>=.30,positive=win.sum()>=16,use=avg['cost'][10]>=.5,
                     recognition=avg['cost'][11]>=.8)
        for k in ['Whole','Wide','Invert']:
            gates[k]=diff[k][1]>0
    else:
        gates.update(retain=diff['Whole'][0]>=-.05,use=avg['cost'][10]<=.25)
    return clean(dict(rows=arr,mean=avg,gains=diff,failed=np.array(SEEDS)[~win],
                      gates={k:bool(w) for k,w in gates.items()},passed=all(bool(w) for w in gates.values()),
                      bounds=[ci(v[:,4,k]) for k in range(len(METHODS))]))


def aggregate(result):
    v=np.array([r['rows']['saved'] for r in result.values()],float)[:,:,4]
    x=(v[:,:,0]-v[:,:,3]).mean(0)
    idx=np.random.default_rng(828).integers(20,size=(20000,20))
    return [x.mean().item(),*np.quantile(x[idx].mean(1),[.025,.975]).tolist()]


if __name__=='__main__':
    result={}
    for cell in CELLS:
        r=summarize(*cell)
        key=' '.join(cell)
        result[key]=r
        print(key,r['passed'],[k for k,v in r['gates'].items() if not v],len(r['failed']))
        print('Joint',np.round(np.array(r['mean']['saved'][4])*100,1))
        print('Costs',np.round(np.array(r['mean']['cost'][5:],float),3))
    joint=aggregate(result)
    print('Select vs Always',joint)
    (BASE/'summary.json').write_text(json.dumps(dict(methods=METHODS,windows=LABELS,results=result,
                 versus_always=joint),indent=2,allow_nan=False)+'\n')
