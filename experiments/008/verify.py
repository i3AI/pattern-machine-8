"""Audit causal training boundaries, feedback isolation, widths and all forecasts."""
import json
import numpy as np
from run import BASE, MODELS, WIDTHS, B, block, world, run, messages, predict, inputs, bias, ridge, taps
from score import SEEDS, load, summarize

assert sorted(int(p.stem) for p in (BASE/'runs').glob('*.npz')) == list(SEEDS)
assert json.loads((BASE/'summary.json').read_text()) == summarize()
for seed in SEEDS:
    r = load(seed)
    env = world(seed)
    x,y,sig = env['x'],env['y'],env['signal']
    assert int(r['seed'])==seed and env['lag']==r['lag']
    assert all(np.isfinite(v).all() for v in r.values())
    np.testing.assert_allclose(sig[0]-sig[1],sig[3],atol=1e-12)
    for k in range(4):
        ix = block(0 if k<2 else 7)
        assert np.array_equal(r['base'][k], ridge(bias(taps(y[k],ix)),y[k,ix+1]))
    for i in range(2,10):
        ix = block(i)
        bus = messages(r,x,i)
        for j,z in enumerate(bus):
            assert z.shape == (B,WIDTHS[j])
            steps = 7 if j==4 else 63
            values = (z+3)*steps/6
            assert values.min()>=0 and values.max()<=steps
            np.testing.assert_allclose(values,np.round(values),atol=1e-12)
        assert np.array_equal(bus[5][:,:2],bus[6])
        if i<=3:
            assert np.array_equal(bus[0],bus[2])
        if i in (2,8):
            for k in ([0,1] if i==2 else [2,3]):
                error = y[k,ix+1]-bias(taps(y[k],ix)) @ r['base'][k]
                for name,z in zip(MODELS,inputs(bus,sig[k,ix])):
                    assert np.array_equal(r[f'head_{name}_{k}'],ridge(bias(z),error))
        if i==2:
            continue
        n = 4 if i==9 else 2
        target = y[:n,ix+1]
        predictions = np.stack([predict(r,env,bus,k,i) for k in range(n)])
        mse = ((predictions-target[:,None])**2).mean((2,3))
        assert np.array_equal(r['original'][i-3],mse[:2])
        if i==9:
            assert np.array_equal(r['test'],mse)
        for name,a in [('obs',x[ix][::32]),('target',target[:,::32]),
                       ('bus',np.column_stack(bus)[::32]),('forecast',predictions[:,:,::32])]:
            assert np.array_equal(r[f'{name}_{i}'], a)
    if seed==80800:
        replay = run(seed)
        assert all(np.array_equal(v,replay[k]) for k,v in r.items())
        # Alter both late learners even before they arrive. No effect on original paths.
        env['y'][2:] = np.random.default_rng(1).normal(size=y[2:].shape)
        changed = run(seed,env)
        assert np.array_equal(r['original'],changed['original'])
        assert np.array_equal(r['forecast_9'][:2],changed['forecast_9'][:2])
        assert not np.array_equal(r['forecast_9'][2:],changed['forecast_9'][2:])
        # Test perturbations must not reach any head or projection.
        env = world(seed)
        env['x'][block(9)[0]:] *= -1
        env['y'][:,block(9)[0]+1:] *= -1
        altered = run(seed,env)
        for k in r:
            if not k.startswith(('target','obs','test','forecast','original','bus')):
                assert np.array_equal(r[k],altered[k]), k
        assert np.array_equal(r['original'][:-1], altered['original'][:-1])
print('20 seeds, all heads, code widths, costs in bits, traces, error windows, replay and isolation passed.')
