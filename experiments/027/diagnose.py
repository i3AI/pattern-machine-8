"""Post hoc sender and earlier-reader comparisons for whole-pattern codes."""
import json,sys
import numpy as np
from score import CELLS,load,score,clean
from run import BASE,SEEDS,METHODS,K,learner,outputs

KEEP=[0,3,4,6,7]
NAMES=['Whole','Fixed whole','Wide whole','Old whole','Broken whole']


def file(s,*cell):
    return BASE/'diagnostics'/('_'.join(map(str,[s,*cell]))+'.npz')


def replay(a,s):
    t,b=a['times'],a['bounds']
    p,meta,info=learner(s,a['x'][t],b,True)
    np.testing.assert_array_equal(p[:,0].astype('f'),a['content'][:,1])
    np.testing.assert_array_equal(p[:,0],p[:,1])
    np.testing.assert_array_equal(meta,a['meta'])
    ix=a['query'].clip(min=0)
    np.testing.assert_array_equal(p[ix,0],a['forecast'][:,1])
    out=outputs(a,t,b,p)
    new={**a,**out,'forecast':p[ix],'content':p.astype('f')}
    scores=score(new)['saved'][:,KEEP]
    # Same noise and query. Compare changes in the forecast as the earlier cue flips.
    goals=a['answer'][-2*K:]
    delta=goals[:K]-goals[K:]
    valid=np.linalg.norm(delta,axis=1)>1e-6
    pred=np.concatenate([a['forecast'][-2*K:],p[ix[-2*K:]][:,KEEP[1:]]],axis=1)
    good=np.einsum('id,ijd->ij',delta,pred[:K]-pred[K:])>0
    return dict(saved=scores,pred=p[ix][:,KEEP],state=info[ix],
                probe_gain=out['probe_gain'][:,KEEP],good=good[valid].sum(0),count=valid.sum())


def summarize(cell):
    x=[]
    for s in SEEDS:
        with np.load(file(s,*cell)) as data:x.append(dict(data))
    v=np.stack([a['saved'] for a in x])
    idx=np.random.default_rng(827).integers(20,size=(20000,20))
    def ci(y):
        return [float(y.mean()),*np.quantile(y[idx].mean(1),[.025,.975]).tolist()]
    w=v[:,4,0]
    return clean(dict(rows=v,mean=v.mean(0),wins=int((w>0).sum()),joint=ci(w),
                      fixed=ci(w-v[:,4,1]),broken=ci(w-v[:,4,4]),
                      good=np.sum([a['good'] for a in x],axis=0),count=int(sum(a['count'] for a in x))))


if __name__=='__main__':
    if len(sys.argv)>1:
        s=int(sys.argv[1])
        for cell in CELLS:
            np.savez_compressed(file(s,*cell),**replay(load(s,*cell),s))
    else:
        result={}
        for cell in CELLS:
            r=summarize(cell)
            result[' '.join(cell)]=r
            print(cell,r['wins'],np.round(np.array(r['mean'],float)[[0,1,2,3,4,7]],3),
                  'correct',np.array(r['good'])[[0,1,3,5,9,10]]/r['count'])
        (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
