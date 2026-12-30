"""Recompute all trajectories, independently check coincidence scores and causal cuts."""
import json
import numpy as np
from run import (BASE, SIZES, world, preserve, candidates, run, screen, test_link, quant,
                 SCREEN, SEARCH, TEST, N, ORIGIN)
from score import summarize, load, SEEDS

assert sorted(p.stem for p in (BASE/'runs').glob('*.npz')) == sorted(
    f'{s}_{k}' for s in SEEDS for k in SIZES)
summary = json.loads((BASE/'summary.json').read_text())


def direct(a,b,e):
    m = np.einsum('ti,tj,tk->ijk',a,b,e) / len(e)
    return np.sum(m*m)


for k in SIZES:
    assert summary[str(k)] == summarize(k)
    for seed in SEEDS:
        r = load(seed,k)
        assert r['seed']==seed and r['k']==k and all(np.isfinite(v).all() for v in r.values())
        env = world(seed)
        prev = preserve(env)
        assert np.array_equal(r['target'],prev['target'][::32])
        assert np.array_equal(r['path'],prev['path'])
        assert (r['path'][-1]>=0).sum()==1 and r['path'][-1,r['stable']]>=0
        assert r['path'][-1,r['stable']]<=ORIGIN-2048
        x,pair,replacement = candidates(seed,k,env['hidden'])
        assert np.array_equal(pair,r['pair'])
        assert np.array_equal(x[:,pair],env['hidden'])
        assert np.array_equal(quant(x),x)
        err = quant((prev['target']-prev['old'])/prev['scale'])
        for case in ('present','absent'):
            if case=='absent':
                x[:,pair[1]]=replacement
                assert np.array_equal(x[:,pair[0]],env['hidden'][:,0])
                assert not np.array_equal(x[:,pair[1]],env['hidden'][:,1])
            a = {key[len(case)+1:]:v for key,v in r.items() if key.startswith(case+'_')}
            assert len(set(map(tuple,a['sparse'])))==k-1 and (np.diff(a['sparse'],axis=1)!=0).all()
            assert (np.diff(a['proposals'],axis=1)!=0).all()
            assert np.array_equal(a['proposals'][-1],pair)
            assert np.array_equal(a['predictions'][4],prev['old'][::32])
            assert np.array_equal(a['predictions'][5],prev['alone'][::32])
            assert np.array_equal(a['predictions'][:4,:TEST//32],
                                  np.broadcast_to(prev['old'][None,:TEST:32],(4,TEST//32,2)))
            first,second = a['proposals'][0]
            assert first==a['first'].max(1).argmax() and second==a['second'].max(1).argmax()
            # Independent direct sums for top nominees on every seed and delay.
            pool = np.einsum('tid,i->td',x[:SCREEN+4],a['signs'])/np.sqrt(k)
            for lag in range(1,5):
                score = direct(x[4:SCREEN+4,first],pool[4-lag:-lag],err[:SCREEN])
                np.testing.assert_allclose(score,a['first'][first,lag-1],atol=1e-12)
                score = direct(x[SCREEN+4:SEARCH+4,first],x[SCREEN+4-lag:SEARCH+4-lag,second],
                               err[SCREEN:SEARCH])
                np.testing.assert_allclose(score,a['second'][second,lag-1],atol=1e-12)
            i,j = a['proposals'][2]
            h = int(a['all_lag'])
            np.testing.assert_allclose(a['all_peak'],direct(x[4:SEARCH+4,i],
                                       x[4-h:SEARCH+4-h,j],err[:SEARCH]),atol=1e-12)
            assert a['all_peak']>=a['sparse_scores'].max()-1e-12
            for j,proposal in enumerate(a['proposals']):
                assert bool(a[f'accept_{j}'])==bool(a[f'gain_{j}']>.06)
                assert np.array_equal(a['inputs'][j],x[4::32,proposal])
                if not a[f'accept_{j}']:
                    assert np.array_equal(a['predictions'][j],a['predictions'][4])
        again = run(seed,k)
        for key,v in again.items():
            if not key.endswith('_seconds'):
                assert np.array_equal(r[key],v), (key,seed,k)
        if seed==81000:
            # Modify all future samples and outcomes, first at screening, then test.
            x,_,_ = candidates(seed,k,env['hidden'])
            x[4+SEARCH:] *= -1
            err[SEARCH:] *= -1
            z = screen(seed,x,err)
            assert np.array_equal(z['proposals'],r['present_proposals'][:3])
            x,_,_ = candidates(seed,k,env['hidden'])
            x[4+TEST:] *= -1
            prev['target'][TEST:] *= -1
            _,gain,ok,link = test_link(x,r['present_proposals'][0],prev)
            assert gain==r['present_gain_0'] and ok==r['present_accept_0']
            assert np.array_equal(np.r_[link.encoder.transform[0],link.encoder.transform[1].ravel(),
                                        link.head.ravel()],r['present_link_0'])
    print(k,'all 20 paired replays, screening statistics, validation, stable link and causal cuts passed.',flush=True)
