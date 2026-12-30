"""Train outgoing codes using only the first two receivers. No transfer feedback."""
from pathlib import Path
from importlib import import_module
import sys
import numpy as np
from pm8.unit import bias, taps, code, quant, ridge
from pm8.message import Message, Projection

prior = import_module('experiments.007.run')
block, history, B = prior.block, prior.history, prior.B
BASE = Path(__file__).resolve().parent
MODELS = ['balanced','pooled','frozen','narrow','coarse','wide','one','oracle','alone']
OUTLETS = ['shared','joint','specialA','specialB','narrowA','narrowB']
WIDTHS = [2,2,2,2,4,4,2,2,0]


def world(seed):
    rng = np.random.default_rng(seed)
    n = prior.START + 10*B+1
    lag = int(rng.integers(1,5))
    symbols = rng.choice([-1,1], size=(n,6))
    signs = np.zeros_like(symbols)
    signs[lag:] = symbols[lag:]*symbols[:-lag]
    s,u,v = np.split(signs, 3, axis=1)
    signal = np.stack([(s+u)/np.sqrt(2), (s+v)/np.sqrt(2), s, (u-v)/np.sqrt(2)])
    def mix(a):
        q = np.linalg.qr(rng.normal(size=(a.shape[1],)*2))[0]
        return a @ q + rng.normal(0,.06,a.shape)
    x = mix(symbols)
    noise = np.cumprod(np.where(rng.random((4,n,2))<.01, -1, 1), axis=1)
    y = np.stack([mix(2.5*z+np.vstack((np.zeros(2),a[:-1]))) for z,a in zip(noise,signal)])
    return dict(x=x, y=y, lag=lag, signal=signal, symbols=symbols)


def local_fit(y, i):
    ix = block(i)
    w = ridge(bias(taps(y,ix)), y[ix+1])
    e = y[ix+1] - bias(taps(y, ix)) @ w
    return w, np.sqrt((e*e).mean(0))


def fit_senders(x, teachers, base, scale):
    # The API receives only A and B. Save all map snapshots for independent replay.
    maps = {k:Message() for k in OUTLETS}
    saved = {}
    for i in [1,3,4,5,6,7]:
        ix = block(i)
        features = history(x,ix)
        projection = Projection(features)
        a,b = [quant((y[ix+1]-bias(taps(y,ix)) @ w)/sd)
               for y,w,sd in zip(teachers,base,scale)]
        left,right = projection.fit(a),projection.fit(b)
        fits = [projection.fit(a,b), projection.fit(np.column_stack([a,b])), left,right,
                (left[0], left[1][:,:1]), (right[0],right[1][:,:1])]
        saved[f'mu_{i}'] = projection.mu
        for (name,m), p in zip(maps.items(),fits):
            m.align(features,p)
            saved[f'{name}_{i}'] = m.transform[1]
    return saved


def messages(r, x, i):
    # Use only maps learned before this block. Block 3 calibrates the heads.
    j = 1 if i in (2,3) else min(i-1,7)
    design = history(x,block(i))
    def raw(name, step=j):
        return code(design,(r[f'mu_{step}'],r[f'{name}_{step}']))
    private = np.column_stack([raw('specialA'),raw('specialB')])
    coarse = np.rint((np.clip(private,-3.,3.)+3.)*7/6)*6/7-3.
    return [quant(raw('shared')),quant(raw('joint')),quant(raw('shared',1)),
            quant(np.column_stack([raw('narrowA'),raw('narrowB')])),
            coarse, quant(private), quant(private[:,:2])]


def inputs(bus, signal):
    return [*bus, quant(signal)]


def fit_heads(r, env, bus, k, i):
    ix = block(i)
    y = env['y'][k]
    residual = y[ix+1]-bias(taps(y,ix)) @ r['base'][k]
    for name, z in zip(MODELS, inputs(bus,env['signal'][k,ix])):
        r[f'head_{name}_{k}'] = ridge(bias(z),residual)


def predict(r, env, bus, k, i):
    ix = block(i)
    local = bias(taps(env['y'][k],ix)) @ r['base'][k]
    forecasts = [local+bias(z) @ r[f'head_{m}_{k}']
                 for m,z in zip(MODELS,inputs(bus,env['signal'][k,ix]))]
    return np.stack([*forecasts,local])


def run(seed, env=None):
    env = world(seed) if env is None else env
    x,y = env['x'], env['y']
    base,scale = [np.stack(a) for a in zip(*(local_fit(z,0 if k<2 else 7)
                                            for k,z in enumerate(y)))]
    r = dict(seed=seed,lag=env['lag'],base=base,scale=scale)
    r.update(fit_senders(x,y[:2],base[:2],scale[:2]))
    scores = []
    for i in range(2,10):
        bus = messages(r,x,i)
        if i in (2,8):
            for k in ([0,1] if i==2 else [2,3]):
                fit_heads(r,env,bus,k,i)
        if i==2:
            continue
        count = 4 if i==9 else 2
        ix = block(i)
        pred = np.stack([predict(r,env,bus,k,i) for k in range(count)])
        target = y[:count,ix+1]
        mse = ((pred-target[:,None])**2).mean((2,3))
        scores.append(mse[:2])
        if i==9:
            r['test'] = mse
        # Preserve matched traces as well as exact weights for all 4096 origins.
        take = np.arange(0,B,32)
        r[f'obs_{i}'] = x[ix[take]]
        r[f'forecast_{i}'] = pred[:,:,take]
        r[f'target_{i}'] = target[:,take]
        r[f'bus_{i}'] = np.column_stack(bus)[take]
    r['original'] = np.stack(scores)
    return r


if __name__=='__main__':
    seed=int(sys.argv[1])
    record=run(seed)
    np.savez_compressed(BASE/'runs'/f'{seed}.npz',**record)
    print(seed,record['lag'],flush=True)
