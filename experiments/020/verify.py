"""Regenerate saved streams and audit selection, isolation, intervention and scoring."""
import json,sys
import numpy as np
from pm8.unit import features,quant,bias,ridge
from run import BASE,BLOCK,N,TRAIN,SEEDS,DOMAINS,LOCAL,world,learn,evaluate
from score import KEYS,load,summarize
from diagnose import summarize as diagnosis


def independent(r,w,teacher,d,emitted):
    fit=np.arange(TRAIN-4*BLOCK,TRAIN)
    stream=w['streams'][teacher]
    values=stream['history'][fit]
    target=stream['y'][fit]
    # Refit the two controller readouts and the full interaction reference.
    def solve(context,indices):
        h=stream['history'][indices]
        x=np.einsum('nc,nkd->ndck',context,h).reshape(len(indices)*h.shape[2],-1)
        y=stream['y'][indices].reshape(-1)
        return ridge(x,y).reshape(-1,6)
    for j in range(3):
        head=solve(bias(emitted[-4*BLOCK:,j]),fit)
        np.testing.assert_allclose(head,r['heads'][j],atol=1e-10)
    original=solve(bias(emitted[:BLOCK,0]),np.arange(BLOCK,2*BLOCK))
    np.testing.assert_allclose(original,r['original'],atol=1e-10)
    tensor=solve(bias(features(w['cue'][fit])),fit)
    np.testing.assert_allclose(tensor,r['tensor'],atol=1e-10)
    z=quant((features(r['cue'])-r['mu'])@r['maps'][0])
    np.testing.assert_array_equal(z,r['z'][:,0])
    controls=bias(z)@r['heads'][0]
    np.testing.assert_allclose(controls,r['weights'][:,0],atol=1e-10)
    # Direct construction of vote targets, without using the stored weight mask.
    signs=r['signs']
    idx=np.arange(len(signs))
    pos=np.stack([r['lags'][(signs[:,i]!=signs[:,i+1]).astype(int)] for i in (0,2)],axis=1)
    np.testing.assert_array_equal(pos,r['votes'])
    h=r['clean']
    noise=w['streams'][d]['noise'][TRAIN:]
    truth=h[idx[:,None],pos].mean(1)+noise
    np.testing.assert_allclose(truth,r['target'],atol=1e-12)
    np.testing.assert_allclose(h[idx[:,None],r['lags']].sum(1)-truth+2*noise,r['swapped'],atol=1e-12)
    np.testing.assert_allclose((controls[:,:,None]*r['history']).sum(1),r['pred'][:,0],atol=1e-12)
    for j,position in enumerate((pos[:,0],r['unused'])):
        if j:
            assert not np.isin(position,r['lags']).any()
        updated=h.copy()
        updated[idx,position]+=r['step']
        target_change=updated[idx[:,None],pos].mean(1)+noise-truth
        observed_change=r['edits'][j]-r['pred'][r['odd']]
        np.testing.assert_allclose(target_change[r['odd']],observed_change[:,-1],atol=1e-11)
        expected=controls[idx,position,None]*r['step']
        np.testing.assert_allclose(expected[r['odd']],observed_change[:,0],atol=1e-11)
    # Stable scalar search for an independent subset of the held-out and seen queries.
    for qi in [0,1,104,295,1268,2035]:
        for channel in range(r['history'].shape[2]):
            retrieved=[]
            for k in range(values.shape[2]):
                cue_cost=np.square(w['cue'][fit]-r['cue'][qi]).sum(1)
                x_cost=np.square(quant(values[:,:,k]/2)-quant(r['history'][qi,:,channel]/2)).sum(1)
                order=np.argsort(np.rint((cue_cost+x_cost)*10.5**2),kind='stable')[:5]
                retrieved.append(quant(target[order,k]/2).mean())
            np.testing.assert_allclose(2*np.mean(retrieved),r['pred'][qi,5,channel],atol=1e-12)


def verify(seed):
    w=world(seed)
    assert (w['signs'][:TRAIN].prod(1)==1).all()
    assert np.unique(w['signs'][:TRAIN],axis=0).shape==(32,6)
    assert np.unique(w['signs'][w['odd']],axis=0).shape==(32,6)
    assert (w['signs'][w['odd']].prod(1)==-1).all()
    for teacher in DOMAINS:
        unit,training,emitted=learn(w,teacher)
        for d in DOMAINS:
            r=load(seed,teacher,d)
            assert r['seed']==seed
            regenerated=evaluate(unit,w,d,training)
            for k,v in regenerated.items():
                assert np.isfinite(v).all()
                np.testing.assert_array_equal(v,r[k])
            independent(r,w,teacher,d,emitted)
        # Change future teacher outcomes and all nonteaching data. No resulting fit may change.
        secondary=DOMAINS[1-DOMAINS.index(teacher)]
        source=w['streams'][teacher]
        y=source['y'].copy()
        y[TRAIN:]+=10
        perturbed=dict(w,streams={teacher:dict(source,y=y)})
        other,err,live=learn(perturbed,teacher)
        np.testing.assert_array_equal(live,emitted)
        np.testing.assert_array_equal(err,training)
        for name in ('readers','first','local','tensor','direct','keys','payload'):
            np.testing.assert_array_equal(getattr(other,name),getattr(unit,name))
        # Perturb a whole training block's targets, including the very first response due.
        y[6*BLOCK:7*BLOCK]-=2
        _,_,changed=learn(perturbed,teacher)
        np.testing.assert_array_equal(changed[:6*BLOCK],emitted[:6*BLOCK])
        assert not np.allclose(changed[6*BLOCK:],emitted[6*BLOCK:])
        a,b=load(seed,teacher,teacher),load(seed,teacher,secondary)
        for k in ('weights','z','heads','original','lags','votes'):
            np.testing.assert_array_equal(a[k],b[k])


if __name__=='__main__':
    if len(sys.argv)>1:
        verify(int(sys.argv[1]))
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==80
        for t,d in KEYS:
            r=json.loads((BASE/'summary.json').read_text())['results'][t+'_'+d]
            assert r==json.loads(json.dumps(summarize(t,d)))
            assert r['passed']
            assert json.loads((BASE/'diagnostic.json').read_text())[t+'_'+d]==diagnosis(t,d)
            for k,s in enumerate(SEEDS):
                a=load(s,t,d)
                sse=np.linalg.norm(a['pred'][::2]-a['target'][::2,None],axis=(0,2))**2
                np.testing.assert_allclose(1-sse/sse[LOCAL],r['seeds'][k])
        print('All 80 archives, held-out scores and compression diagnostics verified')
