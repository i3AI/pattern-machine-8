"""Audit archived measurement counts, predictions, causal inputs and reruns."""
import json
import numpy as np
from run import BASE, CASES, MODELS, GAPS, run, bias, features, quant
from score import SEEDS, summarize

assert sorted(p.stem for p in (BASE/'runs').glob('*.npz')) == list(map(str, SEEDS))
assert json.loads((BASE/'summary.json').read_text()) == summarize()
for seed in SEEDS:
    with np.load(BASE/'runs'/f'{seed}.npz') as rec:
        r = dict(rec)
    assert int(r['seed']) == seed and np.argmin(r['costs']) == r['selected']
    assert all(np.isfinite(a).all() for a in r.values())
    assert r['route'] >= 0
    for c in CASES:
        a, p, y, z = [r[c+'_'+k] for k in ('inputs', 'outputs', 'targets', 'codes')]
        assert p.shape == (len(MODELS), 2, GAPS.size, 2) and y.shape == p.shape[1:]
        np.testing.assert_allclose(a[1], bias(a[4]) @ r['maps'][r['selected']])
        for k, j in [(0, 1), (5, 2), (6, 3)]:
            # Reconstruct from saved causal inputs with no access to the omitted message.
            direct = quant(bias(features(np.column_stack((a[0], a[j])))) @ r['inverse'])
            assert np.array_equal(direct, z[k])
        for pred, code in zip(p, z):
            np.testing.assert_allclose(pred[0], bias(code) @ r['readers'][0])
    for key in ('targets', 'outputs', 'codes'):
        sl = slice(None) if key == 'targets' else 1
        assert np.array_equal(r['false_'+key][sl], r['straight_'+key][sl])
    assert np.array_equal(r['false_inputs'][0], r['straight_inputs'][0])
    assert np.array_equal(r['false_inputs'][1], r['turn_inputs'][1])
    assert np.array_equal(r['turn_inputs'][2], r['straight_inputs'][2])
    if seed in (80500, 80519):
        replay = run(seed)
        assert all(np.array_equal(v, replay[k]) for k, v in r.items())
print('All 20 lifetimes, 3 branches, 48 gaps, 64 ticks, 10 models and both outputs verified.')
