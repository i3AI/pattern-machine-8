"""Reconstruct all outcomes, compare time windows and enforce experimental isolation."""
import json
from itertools import combinations
import numpy as np
from run import (world, baseline, run, BASE, CASES, N, E, START, TRAIN, CHECK, Link,
                 CHANGES, privileged)
from score import load, summarize, SEEDS, WINDOWS, savings

assert sorted(p.stem for p in (BASE/'runs').glob('*.npz')) == sorted(
    f'{s}_{case}' for s in SEEDS for case in CASES)
summary = json.loads((BASE/'summary.json').read_text())


def validate(r, k, env, err):
    x = env['streams']
    current = {}
    forecasts = []
    pointer = 0
    for j,path in enumerate(r['paths'][k]):
        ix = j*E + np.arange(E)
        assert len(current)<=2
        assert {a:link.birth for a,link in current.items()} == {a:path[a] for a in np.flatnonzero(path>=0)}
        assert all(link.birth+E<=ix[0] for link in current.values())
        pred = {a:link.correction(x[a],START+ix) for a,link in current.items()}
        forecasts.append(sum(pred.values(), np.zeros((E,2))))
        candidate = r['probes'][k,j]
        if k==2 and j>=6:
            assert candidate==-1
            continue
        while pointer in current:
            pointer = (pointer+1)%6
        assert pointer==candidate
        pointer = (pointer+1)%6
        possible = {**current,candidate:Link(x[candidate],START+ix,err[ix],r['scale'],ix[0])}
        # Compute an independent table of all candidate validation costs.
        subset = ix[CHECK:]
        validation = {a:link.correction(x[a],START+subset) for a,link in possible.items()}
        def mse(keys):
            return np.sum((err[subset]-sum(validation[a] for a in keys))**2)
        initial = mse(())
        def cost(keys):
            ratio = mse(keys)/initial
            if k==1:
                ratio = 1+sum(mse((a,))/initial-1 for a in keys)
            return ratio+.03*(len(keys)+len(set(current)^set(keys)))
        options = [keys for size in range(3) for keys in combinations(possible,size)]
        best = min(options,key=cost)
        current = {a:possible[a] for a in best}
    return np.concatenate(forecasts)


for case in CASES:
    assert summary[case]==summarize(case)
    for seed in SEEDS:
        r = load(seed,case)
        assert all(np.isfinite(v).all() for v in r.values()) and r['seed']==seed
        env = world(seed,case)
        assert np.array_equal(r['order'],env['order'])
        local,scale,w = baseline(env['y'])
        assert np.array_equal(scale,r['scale']) and np.array_equal(w,r['baseline'])
        target = env['y'][START+1:]
        error = target-local
        corrections = [validate(r,k,env,error) for k in range(3)]
        assert np.array_equal(corrections[0][:6*E],corrections[2][:6*E])
        corrections += [privileged(env,error,scale),np.zeros_like(local)]
        if case == 'interaction':
            corrections.append(privileged(env,error,scale,joint=True))
            twin = world(seed,'symbols')
            assert np.array_equal(twin['streams'],env['streams'])
        predictions = local+np.stack(corrections)
        assert np.array_equal(predictions[:,r['index']],r['predictions'])
        assert np.array_equal(target[r['index']],r['target'])
        assert np.array_equal(env['streams'][:,START+r['index']],r['inputs'])
        for start,stop in WINDOWS.values():
            mse = ((predictions[:,start:stop]-target[start:stop])**2).mean((1,2))
            np.testing.assert_allclose(savings(r,start,stop),1-mse/mse[4],atol=1e-12)
        if seed==80900:
            # Vary all future inputs and outcomes halfway through production.
            cut = 17*E+512
            env['streams'][:,START+cut:] *= -1
            env['y'][START+cut+1:] *= -1
            altered = run(seed,case,env)
            prefix = r['index']<cut
            assert np.array_equal(r['predictions'][:,prefix],altered['predictions'][:,prefix])
            assert np.array_equal(r['paths'][:,:18],altered['paths'][:,:18])
    print(case,'20 lifetimes, decisions, forecasts, branch and time windows passed.',flush=True)
