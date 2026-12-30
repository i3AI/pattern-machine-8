"""Cross retrieval key with returned prediction, reusing only measured exposures."""
import json
import numpy as np
from pm8.unit import quant,bias,ridge
from score import load,queries,savings
from run import BASE,SEEDS,DOMAINS,SPEEDS,BLOCK


def replay(a):
    z=a['x'][a['times']]
    stop=int(a['stop'])
    train=np.arange(stop-4*BLOCK,stop)
    train=train[train%BLOCK!=BLOCK-1]
    use=np.flatnonzero(a['times']>=a['cut'])[:-1]
    rows,q,y,_=queries(a)
    delta=quant(np.diff(z,axis=0,prepend=z[:1])/8)
    pred=[]
    for j in [0,2]:
        ids=a['neighbors'][:,j]+1
        for value in (a['error'],delta):
            signal=quant(value[ids].mean(1))
            inputs=bias(np.column_stack((z,np.roll(z,1,axis=0),signal)))
            fit=ridge(inputs[train],z[train+1])
            pred.append(inputs@fit)
            if value is a['error']:
                np.testing.assert_allclose(pred[-1][use],a['pred'][use,j],atol=1e-10)
    p=np.stack([*pred,a['pred'][:,-1]],1)
    w=ridge(bias(z[stop-BLOCK:stop-1]),z[stop-BLOCK+1:stop])
    np.testing.assert_allclose(bias(z[use])@w,a['issued'][use],atol=1e-10)
    out=dict(all=savings(p[use],z[use+1])[:-1],slope=np.diag(w[:-1]).mean())
    for k,g in [('held',0),('novel',2)]:
        out[k]=savings(p[q[rows[:,2]==g]],y[rows[:,2]==g])[:-1]
    return out


def summarize(d,v):
    data=[replay(load(s,d,v)) for s in SEEDS]
    out={k:np.mean([row[k] for row in data],0).tolist() for k in data[0]}
    diff=np.array([row['held'][0]-row['held'][3] for row in data])
    ids=np.random.default_rng(819).integers(20,size=(20000,20))
    out['vs_delta']=[diff.mean(),*np.quantile(diff[ids].mean(1),[.025,.975])]
    return out


if __name__=='__main__':
    result={d:{v:summarize(d,v) for v in SPEEDS} for d in DOMAINS}
    for k,r in result.items():
        for v,z in r.items():
            print(k,v,{j:np.round(a,4) for j,a in z.items()})
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
