"""PYTHONPATH=. python3 experiments/007/run.py SEED"""
from pathlib import Path
import sys
import numpy as np
from pm8.unit import bias, features, quant, ridge, taps
from pm8.message import Message

BASE = Path(__file__).resolve().parent
B = 4096
BLOCKS = 12
MODELS = ['shadow', 'actual', 'self', 'peer', 'frozen', 'shift', 'instant', 'full', 'alone']
SIGNS = np.array([[1,1],[1,-1],[-1,1],[-1,-1]])
START = 6


def world(seed):
    rng = np.random.default_rng(seed)
    n = START + B*BLOCKS+1
    lag = int(rng.integers(1,5))
    missing = int(rng.integers(4))
    rel = rng.choice(np.delete(np.arange(4), missing), size=n)
    rel[START+11*B:] = rng.integers(4, size=n-START-11*B)
    symbols = rng.choice([-1,1], size=(n,2))
    for k in range(lag):
        symbols[k+lag::lag] = symbols[k] * np.cumprod(SIGNS[rel[k+lag::lag]], axis=0)
    slow = np.cumprod(np.where(rng.random((n,2))<.01, -1, 1), axis=0)
    def mix(a):
        q = np.linalg.qr(rng.normal(size=(a.shape[1],)*2))[0]
        return a @ q + rng.normal(0, .06, a.shape)
    x = mix(np.column_stack([symbols, slow]))
    y = mix(2.5*slow+np.roll(SIGNS[rel], 1, axis=0))
    return dict(lag=lag, missing=missing, rel=rel, symbols=symbols, slow=slow, x=x, y=y)


def block(i):
    return START+i*B+np.arange(B)


def history(x, idx):
    return features(x[idx[:,None]-np.arange(5)].reshape(len(idx), -1))


def fit_targets(record, i, local, actual):
    ix = block(i)
    raw = record['y'][ix+1]
    shadow = quant((raw-local)/record['scale'][0])
    return dict(shadow=shadow, actual=quant((raw-actual)/record['scale'][0]),
                self=record['x'][ix[:-1]+1] if i == BLOCKS-2 else record['x'][ix+1], peer=quant(raw/record['scale'][1]),
                frozen=shadow, shift=np.roll(shadow, B//2, axis=0), instant=shadow)


def run(seed, source=None):
    r = world(seed) if source is None else source
    x, y = r['x'], r['y']
    ix = block(0)
    baseline = ridge(bias(taps(y, ix)), y[ix+1])
    def alone(indices):
        return bias(taps(y, indices)) @ baseline
    errors = y[ix+1]-alone(ix)
    r.update(seed=seed, baseline=baseline,
             scale=np.array([np.sqrt((v*v).mean(0)) for v in [errors,y[ix+1]]]))
    senders = {k:Message() for k in MODELS[:7]}
    heads = {}
    forecasts, codes = [], []
    for i in range(1, BLOCKS):
        ix = block(i)
        local = alone(ix)
        target = y[ix+1]
        all_x = history(x, ix)
        def design(k):
            return features(x[ix]) if k == 'instant' else all_x
        actual = local
        if i >= 2:
            messages = {k:m.emit(design(k)) for k,m in senders.items()}
            if i == 2:
                heads = {k:ridge(bias(z), target-local) for k,z in messages.items()}
                heads['full'] = ridge(bias(all_x), target-local)
            else:
                pred = {k:local+bias(z) @ heads[k] for k,z in messages.items()}
                pred.update(full=local+bias(all_x) @ heads['full'], alone=local)
                actual = pred['actual']
                forecasts.append(np.stack([pred[k] for k in MODELS]))
                codes.append(np.stack(list(messages.values())))
        if i == 2 or i == BLOCKS-1:
            continue
        targets = fit_targets(r, i, local, actual)
        for k, m in senders.items():
            if i > 1 and k == 'frozen':
                continue
            # At the train/test boundary, next X already contains the first test
            # relation. Next Y still reflects the last training relation.
            m.update(design(k)[:len(targets[k])], targets[k])
            r[f'mu_{k}_{i}'], r[f'projection_{k}_{i}'] = m.transform
    r.update(heads=np.stack([heads[k] for k in senders]), full=heads['full'])
    pred = np.stack(forecasts)
    truth = y[block(3)[0]+1:]
    err = ((pred-truth.reshape(-1,1,B,2))**2).mean(-1)
    # Exact codes and fixed heads suffice to reconstruct all compressed forecasts.
    r['codes'] = np.rint((np.stack(codes)+3)*10.5).astype(np.uint8)
    r['full_outputs'] = pred[:, -2]
    r['mse'] = err.mean(-1)
    held = r['rel'][block(11)] == r['missing']
    r['test_mse'] = np.stack([err[-1][:,mask].mean(-1) for mask in (~held, held)])
    return r


if __name__ == '__main__':
    seed = int(sys.argv[1])
    rec = run(seed)
    np.savez_compressed(BASE/'runs'/f'{seed}.npz', **rec)
    print(seed, rec['lag'], rec['missing'], flush=True)
