"""Check every reported prediction and timing. Replay both comparisons on one seed."""
import json
import numpy as np
from run import BASE, SIGNS, MODELS, block, run, world, taps, bias, ridge, quant, history, features
from score import SEEDS, load, decode, summarize
import diagnostic

assert json.loads((BASE/'summary.json').read_text()) == summarize()
assert json.loads((BASE/'diagnostic.json').read_text()) == diagnostic.summarize()
for name in ['runs','diagnostics']:
    assert sorted(int(p.stem) for p in (BASE/name).glob('*.npz')) == list(SEEDS)
for seed in SEEDS:
    r = load(seed)
    assert all(np.isfinite(v).all() for v in r.values())
    assert all(np.array_equal(r[k], v) for k, v in world(seed).items())
    h = int(r['lag'])
    assert np.array_equal(r['symbols'][h:]*r['symbols'][:-h], SIGNS[r['rel'][h:]])
    assert not np.any(r['rel'][:block(11)[0]] == r['missing'])
    assert np.unique(r['rel'][block(11)]).size == 4
    assert np.array_equal(r['codes'][0,0],r['codes'][0,1])
    assert np.array_equal(r['heads'][0],r['heads'][1])
    assert np.array_equal(r['heads'][0],r['heads'][4])
    ix = block(2)
    err = r['y'][ix+1]-bias(taps(r['y'], ix)) @ r['baseline']
    with np.load(BASE/'diagnostics'/f'{seed}.npz') as file:
        d = dict(file)
    assert np.array_equal(d['codes'][0,0], d['codes'][0,2])
    assert np.array_equal(d['weights_11'], d['weights_10'])
    for i in range(2,12):
        idx = block(i)
        a = history(r['x'], idx)
        for j, k in enumerate(MODELS[:7]):
            step = 1 if i <= 3 or k == 'frozen' else i-1
            design = features(r['x'][idx]) if k=='instant' else a
            output = quant((design-r[f'mu_{k}_{step}']) @ r[f'projection_{k}_{step}'])
            if i == 2:
                assert np.array_equal(ridge(bias(output),err),r['heads'][j])
            else:
                assert np.array_equal(output,r['codes'][i-3,j]/10.5-3.)
        if i == 2:
            continue
        pred = decode(r,i)
        np.testing.assert_allclose(pred[-1]+bias(a) @ r['full'],pred[-2])
        z = quant(bias(a) @ d[f'weights_{i-1}'])
        assert np.array_equal(z,d['codes'][i-3]/10.5-3.)
        direct = pred[-1] + np.stack([bias(t) @ d['head'] for t in z])
        for outputs,rec in ((pred,r),(direct,d)):
            errors = ((outputs-r['y'][idx+1])**2).mean(-1)
            np.testing.assert_allclose(errors.mean(-1),rec['mse'][i-3])
            if i == 11:
                held = r['rel'][idx] == r['missing']
                for j,mask in enumerate((~held,held)):
                    np.testing.assert_allclose(errors[:,mask].mean(-1),rec['test_mse'][j])
    if seed == 80700:
        replay = run(seed)
        assert all(np.array_equal(v, replay[k]) for k,v in r.items())
        again = diagnostic.diagnose(r)
        assert all(np.array_equal(v, again[k]) for k,v in d.items())
        # Poison all test symbols and all receiver readings after its first test origin.
        independent = world(seed)
        independent['x'][block(11)[0]:] *= -1
        independent['y'][block(11)[0]+1:] *= -1
        stress = run(seed, independent)
        for k in r:
            if k.startswith(('mu_', 'projection_')) or k in ('full','heads','baseline','scale'):
                assert np.array_equal(stress[k],r[k]), k
        assert np.array_equal(stress['codes'][:-1],r['codes'][:-1])
print('20 lifetimes, withheld combinations, fitted heads, all predictions and scores passed.')
print('Primary and diagnostic replay plus test-contamination check passed.')
