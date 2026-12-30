"""Measure hidden reconstructions separately from delayed validation."""
import json
import numpy as np
from run import BASE,B,N,METHODS,WORLDS,CELLS,WINDOWS,SEEDS,load

DRAWS=np.random.default_rng(832).integers(20,size=(20000,20))
def ci(x):
    return [float(x.mean()),*np.quantile(x[DRAWS].mean(1),[.025,.975]).tolist()]


def measure(a):
    side,k,p=a['schedule'].T
    pred=a['pred'].astype(float)
    y=.3*a['target'].astype(float)
    obs=.3*a['samples'][:,0].astype(float)
    future=np.r_[side[1:]!=side[:-1],False]
    loss=((pred-y[:,None])**2).mean(2)
    delayed=((pred-np.roll(obs,-1,axis=0)[:,None])**2).mean(2)
    first=np.array([np.where((side==i)&(k==j))[0][0] for j in range(4) for i in range(2)]).reshape(4,2).max(1)
    valid=np.arange(N)>first[p]
    picked=a['choice'][:,0]
    emitted=picked>=0
    hits=(picked==a['known'])&emitted
    useful=(a['choice'][:,:4]==a['known'][:,None])&(a['choice'][:,:4]>=0)
    shared_probe=emitted&(picked==p)
    out=dict(counts=[int(valid.sum()),int((valid&future).sum()),int(shared_probe.sum()),
                     int((emitted&~shared_probe).sum())])
    for name,(i,j) in WINDOWS.items():
        ix=np.arange(i,j)
        nxt=ix[future[ix]]
        def metrics(l,idx):
            m=np.stack([l[idx[side[idx]==d]].mean(0) for d in range(2)])
            v=1-m/m[:,[-1]]
            return m.mean(0).tolist(),np.vstack([v,np.minimum(*v)]).tolist()
        mse,saved=metrics(loss,ix)
        dm,ds=metrics(delayed,nxt)
        err,total=a['edge_loss'][ix].sum(0)
        out[name]=dict(mse=mse,saved=saved,next_mse=dm,next=ds,
            freq=(a['choice'][ix]>=0).mean(0).tolist(),correct=useful[ix].mean(0).tolist(),
            gated=float((a['scores'][ix,12]>.05).mean()),edge=float(1-err/total),
            n=len(ix),resolved=len(nxt))
    return out


def summary(rows,case):
    r={'rows':rows,'counts':np.array([v['counts'] for v in rows]).sum(0).tolist()}
    v={}
    for k in WINDOWS:
        w={m:np.mean([z[k][m] for z in rows],axis=0).tolist() for m in rows[0][k]}
        v[k]=np.array([z[k]['saved'][2] for z in rows])
        w['bounds']=[ci(y) for y in v[k].T]
        w['next_bound']=ci(np.array([z[k]['next'][2][0] for z in rows]))
        r[k]=w
    full=v['All']
    x=full[:,0]
    diff={METHODS[j]:ci(x-full[:,j]) for j in [1,2,3,4,5,6,9]}
    diff['Fast Locked']=ci(v['Fast'][:,0]-v['Fast'][:,8])
    diff['Final Old']=ci(v['Final'][:,0]-v['Final'][:,7])
    failed=[s for s,y in zip(SEEDS,x) if y<=0]
    if case=='Connected':
        gates={'overall':x.mean()>=.15,'wins':len(failed)<=4,'forecast':r['All']['next'][2][0]>0,
               'old':v['Final'][:,7].mean()>=.15 and diff['Final Old'][0]<=.05}
        for k in ['Initial','Fast','Final']:
            gates[k]=v[k][:,0].mean()>=.2
            gates[k+' route']=r[k]['correct'][0]>=.75
        for k in ['Echo','Link','Average','Direct','Gate direct','Fast Locked']:gates[k]=diff[k][1]>0
    elif case=='Independent':
        gates={'cost':x.mean()>=-.03,'emission':r['All']['freq'][0]<=.1}
    else:gates={'Known':full[:,9].mean()>=.2}
    r.update(contrast=diff,gates={k:bool(y) for k,y in gates.items()},failed=failed)
    return r


def combine(result):
    for w in WORLDS:
        left,right=[result[w+' '+case] for case in ('Connected','Permuted')]
        dif=ci(np.array([a['All']['saved'][2][0]-b['All']['saved'][2][0] for a,b in zip(left['rows'],right['rows'])]))
        right['contrast']['Timing loss']=dif
        right['gates']['continuity']=dif[0]>=.1
    return result


if __name__=='__main__':
    result=combine({' '.join(cell):summary([measure(load(s,*cell)) for s in SEEDS],cell[1]) for cell in CELLS})
    (BASE/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,r in result.items():
        print(k,'failed seeds',len(r['failed']),'failed', [m for m,t in r['gates'].items() if not t])
        print('             ',' '.join(METHODS))
        for w in (WINDOWS if 'Connected' in k else ['All']):
            print(w.ljust(8),np.round(np.array(r[w]['saved'][2])*100,1),
                  'emit, right, gate',np.round(np.array([r[w]['freq'][0],r[w]['correct'][0],r[w]['gated']])*100,1))
        print('next',np.round(np.array(r['All']['next'][2])*100,1))
        if 'Connected' in k:print({m:np.round(np.array(t)*100,1).tolist() for m,t in r['contrast'].items()})
