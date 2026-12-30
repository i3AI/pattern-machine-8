"""Audit against recorded local choices and observations. Reproduce examples from scratch."""
import json
import numpy as np
from run import BASE, MODELS, DOMAINS, power, bias, policy, run
from score import load, summarize, SEEDS, losses

assert sorted(p.stem for p in (BASE/'runs').glob('*.npz')) == sorted(
    f'{s}_{d}' for s in SEEDS for d in DOMAINS)
summary = json.loads((BASE/'summary.json').read_text())
for d in DOMAINS:
    assert summary[d] == summarize(d)
    for seed in SEEDS:
        a = load(seed, d)
        assert a['seed'] == seed and all(np.isfinite(q).all() for q in a.values())
        assert a['decoded'].shape == (10, 320, 2, 2)
        assert np.array_equal(a['rate'][0], a['rate'][-1, ::-1])
        assert np.array_equal(a['decoded'][7], a['decoded'][8])
        assert np.array_equal(a['actions'][0, :64], a['coin'][:64])
        assert np.all((a['actions'][:8] == 0) | (a['actions'][:8] == 1))
        assert np.all(a['actions'][8] == -1) and np.all(a['actions'][9] == 2)
        assert np.array_equal(a['private'], (a['biased'] != a['later']).any(-1))
        np.testing.assert_allclose(a['surprise'], np.log1p(power(a['current']-a['old'])/a['base']))
        for k in (0, 1):
            for i in range(len(MODELS)):
                use = ((a['actions'][i] == k) | (a['actions'][i] == 2)) & (i != 7)
                raw = np.where(use[:, None], a['probe'][:, k], a['primary'][:, k])
                np.testing.assert_allclose(a['decoded'][i, :, k], bias(raw) @ a['reader'][k])
        raw, paid = losses(a)
        np.testing.assert_allclose(paid-raw, np.broadcast_to(np.array([.01]*8+[0.,.02])[:, None], raw.shape))
        # Suppress all unchosen probe messages and all future outcomes from a prefix.
        t = 221
        limited = {key:a[key][:t+1].copy() for key in ('surprise','primary','probe','coin','explore','later')}
        limited['native'] = a['native']
        limited['probe'][np.arange(t+1), 1-a['actions'][0, :t+1]] = np.nan
        limited['later'][t] = 0
        actions, values, gains, pred = policy(limited, 'active')
        assert np.array_equal(actions, a['actions'][0, :t+1]) and np.isfinite(pred).all()
        assert np.array_equal(values, a['values'][0, :t+1])
        assert np.array_equal(gains[:t], a['gains'][0, :t])
        if seed == 80600:
            b = run(seed, d)
            assert all(np.array_equal(a[k], b[k]) for k in a)
    print(d, '20 runs, charges, causal choices, branch integrity and replay passed.')
