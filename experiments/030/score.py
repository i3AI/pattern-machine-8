"""Whole seed comparisons, paired throughout."""
import json
import numpy as np
from run import BASE,SEEDS,WORLDS,METHODS,B,N,load

SLICES={'All':slice(0,N),'A settled':slice(B-2048,B),'B entry':slice(B,B+128),
        'B settled':slice(2*B-2048,2*B),'Return':slice(2*B,2*B+128),'Final':slice(N-2048,N)}
IDX=np.random.default_rng(830).integers(0,len(SEEDS),(20000,len(SEEDS)))


def intervals(x):
    return [float(x.mean()),*np.quantile(x[IDX].mean(1),[.025,.975]).tolist()]


def score(a):
    loss=(a['pred']-a['x'][1:,None])**2
    windows=SLICES.copy()
    if a['name']=='Store':
        windows.update(Release=a['release'],Ordinary=~a['release'])
    return {k:dict(n=len(loss[q]),mse=loss[q].mean(0).tolist()) for k,q in windows.items()}


def summarize(name):
    rows=[score(load(s,name)) for s in SEEDS]
    windows={}
    for key in rows[0]:
        mse=np.array([r[key]['mse'] for r in rows])
        rel=1-mse/mse[:,0:1]
        windows[key]=dict(n=sum(r[key]['n'] for r in rows),mse=mse.mean(0).tolist(),
                       saved=rel.mean(0).tolist(),copy=(1-mse/mse[:,8:9]).mean(0).tolist(),
                       bounds=[intervals(r) for r in rel.T])
    a=np.array([r['All']['mse'] for r in rows])
    gain=1-a/a[:,0:1]
    verdict={}
    for model,old,controls in [(1,6,[5,3,4,2]),(2,7,[5,1])]:
        diffs={METHODS[j]:intervals(gain[:,model]-gain[:,j]) for j in controls}
        failed=[int(s) for s,z in zip(SEEDS,gain[:,model]) if z<=0]
        if name=='Noise':
            gates={'noise':gain[:,model].mean()>=-.05}
        else:
            gates={'all':gain[:,model].mean()>=.05,'wins':len(failed)<=4}
            for k,v in diffs.items():
                gates[k]=v[0]>=-.02 if k=='Reading' else v[1]>0
            for k in ['A settled','B settled','Final','B entry','Return']:
                z=windows[k]['saved'][model]
                gates[k]=z>=-.05 if k in ['B entry','Return'] else z>0
            for k in ['Return','Final']:
                gates['Old '+k]=windows[k]['saved'][old]>0
        verdict[METHODS[model]]=dict(failed=failed,diffs=diffs,gates={k:bool(t) for k,t in gates.items()},
                                     passed=bool(all(gates.values())))
    return dict(windows=windows,verdict=verdict,rows=rows)


if __name__=='__main__':
    summary={name:summarize(name) for name in WORLDS}
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for name,r in summary.items():
        print(name,*METHODS)
        for k,v in r['windows'].items():
            print(k,v['n'],np.round(np.array(v['saved'])*100,2))
        print('MSE',np.round(r['windows']['All']['mse'],5))
        for m,v in r['verdict'].items():
            print(m,len(v['failed']),[k for k,t in v['gates'].items() if not t])
            print({k:np.round(np.array(z)*100,2).tolist() for k,z in v['diffs'].items()})
