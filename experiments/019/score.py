"""Paired comparisons of prospective forecasts and stored contexts."""
import json
import numpy as np
from run import BASE,SEEDS,DOMAINS,SPEEDS,TRAIN,NAMES,BLOCK,SETS,path


def load(s,d,v):
    with np.load(path(s,d,v)) as data:
        return dict(data)


def savings(pred,y):
    loss=((pred-y[:,None])**2).mean((0,2))
    return 1-loss/loss[-1]


def queries(a):
    t=a['times']
    rows=a['rows'][TRAIN:]
    starts=a['starts']
    f=np.arange(TRAIN,len(a['rows']))*8+6
    i=np.searchsorted(t,starts[f])-1
    y=a['x'][starts[f]+1]
    address=a['neighbors'][i]
    event=np.searchsorted(starts,t[address],side='right')-1
    match=(event%8==5)&(a['rows'][event//8,0]==rows[:,0,None,None])
    return rows,i,y,match


def metrics(a):
    rows,i,y,match=queries(a)
    idx={tuple(row):j for j,row in enumerate(rows.tolist())}
    partner=np.array([idx[m^1,off,group,rep] for m,off,group,rep in rows])
    pred=a['pred'][i]
    axis=a['motifs'][rows[:,0],6]
    dot=((pred-pred[partner])*axis[:,None]).sum(2)
    direction=(dot>1e-9)+.5*(abs(dot)<=1e-9)
    result={}
    for j,key in enumerate(SETS):
        m=rows[:,2]==j
        result[key]=savings(pred[m],y[m])
        result[key+'_match']=match[m].mean((0,2))
        result[key+'_direction']=direction[m].mean(0)
        result[key+'_mse']=((pred[m]-y[m,None])**2).mean((0,2))
    t=a['times']
    recent=a['x'][t[i[:,None]-np.arange(2)]]
    paired=(rows[:,2]==0)&(rows[:,0]%2==0)
    result['identical']=int((recent[paired]==recent[partner[paired]]).all((1,2)).sum())
    losses=((pred-y[:,None])**2).sum(2)
    result['worse']=int(((losses[:,0]>losses[:,-1])&(rows[:,2]==0)).sum())
    result['miss']=int((t[i]!=a['starts'][np.arange(TRAIN,len(a['rows']))*8+5]+1).sum())
    onset=(t>=a['cut'])
    result['rate']=onset.sum()/(len(a['x'])-a['cut'])
    result['count']=onset.sum()
    result['blocks']=int(a['stop']//BLOCK)
    for key,which in [('all',onset[:-1]),('early',np.arange(3*BLOCK,5*BLOCK-1)),
                      ('late',np.arange(int(a['stop'])-2*BLOCK,int(a['stop'])-1))]:
        result[key]=savings(a['pred'][:-1][which],a['x'][t[1:][which]])
    return result


def summarize(d,v):
    items=[metrics(load(s,d,v)) for s in SEEDS]
    x={k:np.stack([a[k] for a in items]) for k in items[0]}
    boot=np.random.default_rng(819).integers(20,size=(20000,20))
    def ci(a):
        return [a.mean(),*np.quantile(a[boot].mean(1),[.025,.975])]
    gap={name:ci(x['held'][:,0]-x['held'][:,k]) for k,name in enumerate(NAMES) if k}
    mean={k:v.mean(0).tolist() for k,v in x.items()}
    failed=np.array(SEEDS)[x['held'][:,0]<=0].tolist()
    gates=dict(benefit=mean['held'][0]>=.30,wins=len(failed)<=4,
               specialist=gap['difference'][0]>=-.10,original=mean['held'][6]>=.20,
               all=mean['all'][0]>0,novel=mean['novel'][0]>=.20,match=mean['held_match'][0]>.50,
               **{k:gap[k][1]>0 for k in ('raw','fixed','late','copy')})
    return dict(mean=mean,gaps=gap,failed=failed,passed=all(gates.values()),
                gates={k:bool(v) for k,v in gates.items()},seeds=x['held'].tolist())


if __name__=='__main__':
    result={d:{v:summarize(d,v) for v in SPEEDS} for d in DOMAINS}
    for d in DOMAINS:
        for v,r in result[d].items():
            print(d,v,r['gates'],r['failed'])
            for k in ('early','late','held','held_match','held_direction','seen','novel','all','miss','rate','count'):
                print(k,np.round(r['mean'][k],3))
            print('error vs Difference',np.round(r['gaps']['difference'],4))
    (BASE/'summary.json').write_text(json.dumps(dict(models=NAMES,results=result),indent=2)+'\n')
