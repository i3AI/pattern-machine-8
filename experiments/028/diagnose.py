"""Is an additive local mean fighting the learned correction? Post hoc only."""
import sys,json
import numpy as np
from score import SEEDS,CELLS,load,clean
from run import BASE,N,K,learner,detect,outputs

NAMES=['Select','Select alone','Expert','Expert alone','Local','Copy']


def file(s,*cell):
    return BASE/'diagnostics'/('_'.join(map(str,[s,*cell]))+'.npz')


def extend(a):
    # Use one isolated continuation for each observed pair from the last round.
    idx=np.r_[N-48:N,2*N-48:2*N]
    starts=a['starts']
    ends=np.r_[starts[1:],len(a['x'])]
    chunks=[a['x'][starts[i]:ends[i]] for i in idx]
    off=len(a['x'])+np.r_[0,np.cumsum(list(map(len,chunks)))[:-1]]
    return dict(x=np.vstack([a['x'],*chunks]),starts=np.r_[starts,off],
                stop=np.r_[a['stop'],off+a['stop'][idx]-starts[idx]],m=np.r_[a['m'],a['m'][idx]],
                pairs=np.vstack([a['pairs'],a['pairs'][idx]]))


def measure(a,s):
    b=extend(a)
    t,bounds=detect(b)
    labels=(b['m'][b['starts'].searchsorted(t,side='right')-1]!=b['m'][0]).astype(np.int32)
    p,log=learner(s,b['x'][t],bounds,labels)
    ix=t.searchsorted(b['stop'][2*N:])-1
    assert np.all((ix>=bounds[:-1])&(ix<bounds[1:]))
    np.testing.assert_array_equal(p[ix[:32]],a['forecast'][-32:])
    assert np.isfinite(p).all()
    idx=np.r_[0:16,32:80,16:32,80:128].reshape(2,64)
    full=p[ix[idx]]
    pred=full[:,:,[0,0,5,5,8,9]].copy()
    pred[:,:,[1,3]]-=full[:,:,[8]]
    end=b['stop'][2*N:][idx]
    target=b['x'][end]-b['x'][end-1]
    error=((pred-target[:,:,None])**2).sum(-1)
    losses=np.stack([error[:,w].sum(1) for w in [slice(0,16),slice(16,None),slice(None)]])
    saved=1-losses/losses[:,:,-1:]
    # Change in loss when dropping local = 2 * (target - full) dot L + |L|².
    for i in (0,2):
        delta=2*((target-pred[:,:,i])*pred[:,:,4]).sum(-1)+(pred[:,:,4]**2).sum(-1)
        np.testing.assert_allclose(error[:,:,i+1]-error[:,:,i],delta,atol=1e-10)
    return dict(pred=pred,target=target,saved=saved,pairs=b['pairs'][2*N:][idx])


def summarize(cell):
    v=np.stack([np.load(file(s,*cell))['saved'] for s in SEEDS])
    idx=np.random.default_rng(828).integers(20,size=(20000,20))
    diff=v[:,:,:,[1,3]]-v[:,:,:,[0,2]]
    return clean(dict(mean=v.mean(0),joint=v.min(2).mean(0),delta=diff.mean(0),
                      ci=np.quantile(diff[idx].mean(1),[.025,.975],axis=0)))


if __name__=='__main__':
    if len(sys.argv)>1:
        s=int(sys.argv[1])
        for cell in CELLS:
            np.savez_compressed(file(s,*cell),**measure(load(s,*cell),s))
    else:
        out={' '.join(cell):summarize(cell) for cell in CELLS}
        for k,r in out.items():
            print(k,np.round(np.array(r['mean'])[:,1,:5]*100,1),'Joint',np.round(np.array(r['joint'])[0,:4]*100,1))
        (BASE/'diagnostic.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
