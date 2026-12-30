"""Compare policies on the same stream. A lifetime is one bootstrap unit."""
import json
import numpy as np
from run import BASE,DOMAINS,MODELS,RULES,CYCLES,INITIAL,N,W

SEEDS=range(81300,81320)
WINDOWS=('primary','all','explore','before','switch','late','clear_reverse','weak_reverse')


def load(seed,d):
    with np.load(BASE/'runs'/f'{seed}_{d}.npz') as f:
        return dict(f)


def observations(r):
    action=np.zeros((len(MODELS),N,W),dtype=bool)
    action[np.arange(len(RULES))[:,None],CYCLES,r['choice']]=True
    action[-1]=True
    assert (action[:len(RULES)].sum(2)==1).all() and (r['returned'][7]==0).all()
    applies=action.copy()
    applies[7]=False
    return action,applies


def metrics(r):
    action,applies=observations(r)
    loss=lambda key: ((r[key]-r['truth'])**2).mean(-1)
    before=loss('before')
    gain=(before-loss('after'))[None]*applies[:,:,:,None]
    live=np.broadcast_to((CYCLES>=INITIAL)[:,None],(N,W))
    masks=[live,np.ones_like(live),~live,live&(CYCLES[:,None]<1024),
           live&(CYCLES[:,None]>=1024)&(CYCLES[:,None]<1280),live&(CYCLES[:,None]>=1280),
           live&~r['weak']&r['reverse'],live&r['weak']&r['reverse']]
    def savings(m):
        return gain[:,m].reshape(len(MODELS),-1,2).sum(1)/before[m].reshape(-1,2).sum(0)
    checks=action[:,live]
    def fraction(v,requires_probe=False):
        counts=(checks & v[live]).sum(1)
        if requires_probe:
            counts[7]=0
        return counts/np.maximum(checks.sum(1),1)
    return dict(saved=np.stack([savings(m) for m in masks]),
                counts=np.array([m.sum() for m in masks]),
                available=fraction(r['available'],True),weak=fraction(r['weak']),
                useful=fraction(r['available']&r['weak'],True),
                clear_turn=fraction(~r['weak']&r['reverse']),
                series=np.stack([savings(slice(i,i+128)) for i in range(0,N,128)]))


def summarize(d):
    values=[metrics(load(s,d)) for s in SEEDS]
    group={k:np.stack([v[k] for v in values]) for k in values[0]}
    v=group['saved']
    samples=np.random.default_rng(813).integers(20,size=(20000,20))
    def ci(x):
        return np.stack([x.mean(0),*np.quantile(x[samples].mean(1),[.025,.975],axis=0)],axis=1)
    paired={MODELS[k]:ci(v[:,0,0]-v[:,0,k]) for k in [2,3,4,5]}
    late=ci(v[:,5,0]-v[:,5,1])
    success=(v[:,0,0]>0).all(1)
    m=v.mean(0)
    share=m[0,0,0]/m[0,6,0]
    tests=dict(controls=bool(all((x[:,1]>0).all() for x in paired.values())),
               late=bool((late[:,1]>0).all()),fraction=bool(m[0,6,0]>0 and share>=.65),
               positive=bool(success.sum()>=16),clear=bool((m[6,0]>=-.02).all()),
               echoes=bool((v[:,:,7]==0).all()))
    result={k:x.mean(0).tolist() for k,x in group.items()}
    result.update(total=group['counts'].sum(0).tolist(),passed=all(tests.values()),gates=tests,
                  failed=np.array(SEEDS)[~success].tolist(),share=share,late=late.tolist(),
                  worst=int(np.array(SEEDS)[v[:,4,0,0].argmin()]),
                  primary=ci(v[:,0,0]).tolist(),paired={k:x.tolist() for k,x in paired.items()})
    return result


if __name__=='__main__':
    results={d:summarize(d) for d in DOMAINS}
    (BASE/'summary.json').write_text(json.dumps(dict(models=MODELS,windows=WINDOWS,results=results),indent=2)+'\n')
    for d,r in results.items():
        print(d,r['gates'],r['failed'],r['worst'],r['share'])
        print(np.round(np.array(r['saved'])[[0,4,5,6,7]].transpose(0,2,1)*100,2))
        print('weak & fresh',np.round(np.array(r['useful']),3))
        print('CI',r['primary'],r['paired']['error'],r['late'])
