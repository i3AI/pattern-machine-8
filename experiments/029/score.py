"""Evaluate the two rules independently before taking their minimum."""
import json
import numpy as np
from itertools import product
from run import BASE,WORLDS,CASES,ORDERS,SEEDS,METHODS,ROLES,N,K,M,world,path

LABELS=['Late first','Late second','New 1','New 2','New joint','Known 1','Known 2','Known joint',
        'Timed new 1','Timed new 2','All ticks','History','Input','Both']
CELLS=list(product(WORLDS,CASES,ORDERS))


def load(s,d,c,o):
    with np.load(path(s,d,c,o)) as z:
        return {**world(s,d,c,o),**dict(z)}


def score(a):
    x=a['x']
    t=a['stop']
    assert a['query'][N-192:].min()>=12000
    target=x[t]-x[t-1]
    err=((a['forecast']-target[:,None])**2).mean(2)
    loss=np.full((len(LABELS),M),np.nan)
    counts=np.zeros(len(LABELS),int)
    probes=np.arange(2*N,len(t)).reshape(-1,2,64)
    def put(i,w):
        loss[i]=err[w].mean(0)
        counts[i]=len(w)
    put(0,np.arange(N-192,N))
    put(1,np.arange(2*N-192,2*N))
    timed=a['probe_gain'][:,:,None]*a['forecast'][2*N:]
    for k in (0,1):
        w=probes[:,k,:K].ravel()
        put(2+k,w)
        put(5+k,probes[:,k,K:].ravel())
        loss[8+k]=np.mean((timed[w-2*N]-target[w,None])**2,axis=(0,2))
        counts[8+k]=len(w)
    n=a['starts'][2*N]
    step=np.diff(x[:n],axis=0)
    due=a['due']
    changes=a['content'][a['pos']]*a['gains'][due//128,:,None]
    el=((changes-step[due,None])**2).sum((0,2))
    loss[10]=(el+(step**2).sum()-(step[due]**2).sum())/step.size
    loss[10,6]=np.nan
    counts[10]=n-1
    savings=1-loss/loss[:,[-1]]
    for j in (4,7):savings[j]=np.minimum(savings[j-2],savings[j-1])
    role=np.full((3,2,M),np.nan)
    effect=np.full((3,M),np.nan)
    gains=np.full((3,3),np.nan)
    for j in range(3):
        for k in (0,1):
            w=probes[:,k,:K].ravel()
            w=w[a['role'][w]==j]
            if len(w):
                v=err[w].sum(0)
                role[j,k]=1-v/v[-1]
                counts[11+j]+=len(w)
        savings[11+j]=np.minimum(*role[j])
        h=probes[:,:,:K].ravel()
        h=h[a['role'][h]==j]
        if len(h):
            gains[j]=a['state'][h,4:7].mean(0)
        if len(probes)==2:
            ix=probes[0,:,:K].ravel()
            ix=ix[a['role'][ix]==j]
            out=a['forecast'][ix]-a['forecast'][ix+128]
            truth=target[ix]-target[ix+128]
            result=np.square(out-truth[:,None]).sum(2).mean(0)/36
            effect[j]=1-result if j else result
    b=a['bounds'][0]
    log=a['log'][:b]
    cost=np.array([n-1,b,len(due),log[:,14].sum(),log[:,15].mean(),log[-1,2],
                   (log[:,1]>0).sum(),0.])
    # Branch clocks restart at the end of training. Use query times for scheduling.
    ix=probes[:,:,:K].ravel()
    pos=a['query'][ix]
    cost[-1]=np.mean(t[ix]-a['times'][pos]==a['times'][pos]-a['times'][pos-1])
    return dict(loss=loss,saved=savings,cost=cost,counts=counts,role=role,effect=effect,gains=gains)


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def ci(y):
    idx=np.random.default_rng(829).integers(20,size=(20000,20))
    return [float(y.mean()),*np.quantile(y[idx].mean(1),[.025,.975]).tolist()]


def summarize(*cell):
    rows=[score(load(s,*cell)) for s in SEEDS]
    arr={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    avg={k:v.mean(0) for k,v in arr.items()}
    m=avg['saved']
    v=arr['saved']
    diff={name:ci(v[:,4,0]-v[:,4,k]) for k,name in enumerate(METHODS) if k}
    diff['Ticks']=ci(v[:,10,0]-v[:,10,1])
    diff['Known']=ci(v[:,7,0]-v[:,7,1])
    win=v[:,4,0]>0
    gates=dict(joint=m[4,0]>=.3,positive=win.sum()>=16,old=m[2,6]>=.2,
               familiar=diff['Known'][0]>=-.05,ticks=diff['Ticks'][0]>=-.01)
    if cell[1]=='driven':
        gates.update(roles=m[11:,0].min()>=.3,effect=avg['effect'][1:,0].min()>=.5,
                     spurious=avg['effect'][0,0]<=.1)
        for k in ['Local','Distant']:
            gates[k]=diff[k][1]>0
    return clean(dict(rows=arr,mean=avg,gains=diff,failed=np.array(SEEDS)[~win],
                      gates={k:bool(w) for k,w in gates.items()},passed=all(bool(w) for w in gates.values()),
                      bounds=[ci(v[:,4,k]) for k in range(M)]))


def aggregate(result):
    v=np.array([r['rows']['saved'] for k,r in result.items() if 'reference' in k],float)[:,:,4].mean(0)
    return {METHODS[j]:ci(v[:,0]-v[:,j]) for j in (1,5)}


if __name__=='__main__':
    result={}
    for cell in CELLS:
        r=summarize(*cell)
        key=' '.join(cell)
        result[key]=r
        print(key,r['passed'],[k for k,v in r['gates'].items() if not v],len(r['failed']))
        m=r['mean']
        print('New',np.round(np.array(m['saved'][4])*100,1))
        print('Blend',np.round(np.array(m['saved'],float)[:,0]*100,1))
        if cell[1]=='driven':print('Effect',np.round(np.array(m['effect'])[:,0],2),'Gains',np.round(m['gains'],2))
    full=aggregate(result)
    print('Reference differences',full)
    (BASE/'summary.json').write_text(json.dumps(dict(methods=METHODS,windows=LABELS,results=result,
                 pooled=full),indent=2,allow_nan=False)+'\n')
