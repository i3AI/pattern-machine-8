"""A stronger direction cannot rescue a weaker one."""
import json
import numpy as np
from run import BASE,SEEDS,CELLS,METHODS,DIRS,TICKS,DST,WINDOWS,load

INDEX=np.random.default_rng(831).integers(0,20,(20000,20))
LABELS=DIRS+['Endpoints','Neighbors']

def ci(x):
    return [float(x.mean()),*np.quantile(x[INDEX].mean(1),[.025,.975]).tolist()]


def measure(a):
    loss=a['loss'].mean(axis=(0,1),dtype=float)
    out=dict(train=loss.tolist(),saved=(1-loss/loss[-1]).tolist())
    y=a['x'][TICKS][:,DST].astype(float)*.3
    err=np.mean((a['pred']-y[:,:,None])**2,axis=3)
    for k,(i,j) in WINDOWS.items():
        mse=err[(TICKS>=i)&(TICKS<j)].mean(0)
        v=1-mse/mse[:,[-1]]
        out[k]=dict(mse=mse.tolist(),saved=np.vstack([v,v[:2].min(0),v[2:].min(0)]).tolist())
    return out


def summary(rows):
    out={'rows':rows}
    out['train']={l:np.mean([r[l] for r in rows],axis=0).tolist() for l in ['train','saved']}
    z={}
    for k in WINDOWS:
        out[k]={l:np.mean([r[k][l] for r in rows],axis=0).tolist() for l in ['mse','saved']}
        z[k]=np.array([r[k]['saved'] for r in rows])
        out[k]['bounds']=[ci(col) for col in z[k][:,6,:].T]
    v=z['Final']
    x=v[:,6,0]
    diff={METHODS[j]:ci(x-v[:,6,j]) for j in [2,3,4,5,6]}
    failed=[s for s,y in zip(SEEDS,x) if y<=0]
    drift=ci(v[:,2,1]-z['Initial'][:,2,0])
    gates={'endpoints':x.mean()>=.30,'wins':len(failed)<=4,'neighbors':v[:,7,0].mean()>=.3,
           'old C→A':v[:,1,1].mean()>=.25,'old B→A':v[:,2,1].mean()>=.25,
           'retention':drift[0]>=-.05,'return':z['Return'][:,6,0].mean()>0,
           **{k:diff[k][1]>0 for k in ['Free','Stale','Relay']},'Wide':diff['Wide'][0]>=-.05}
    out.update(contrast=diff,failed=failed,retention=drift,gates={k:bool(y) for k,y in gates.items()},
               passed=bool(all(gates.values())))
    return out


if __name__=='__main__':
    results={}
    for cell in CELLS:
        key=' '.join(cell)
        r=summary([measure(load(s,*cell)) for s in SEEDS])
        results[key]=r
        print(key,'failed',len(r['failed']),[k for k,t in r['gates'].items() if not t])
        print('             ',' '.join(METHODS))
        for k,v in [('Training',r['train']['saved']),('Initial B→A',r['Initial']['saved'][2]),
                    ('Return',r['Return']['saved'][6]),*zip(LABELS,r['Final']['saved'])]:
            print(k.ljust(14),np.round(np.array(v)*100,1))
        print({k:np.round(np.array(d)*100,2).tolist() for k,d in r['contrast'].items()})
    (BASE/'summary.json').write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')
