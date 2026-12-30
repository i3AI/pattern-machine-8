"""Online observation allocation on matched sensor interventions."""
from importlib import import_module
from pathlib import Path
import sys
import numpy as np
from pm8.attention import Attention
from pm8.unit import H, bias, ridge, taps
from pm8.world import B, COUNT, circ

prior = import_module('experiments.003.run')
BASE = Path(__file__).resolve().parent
F, N = prior.FIT, prior.LIMIT
START = 20*B + 40 + 48*np.arange(320)
NOW, LATER = START+11, START+11+H
DOMAINS = ('dials', 'motion')
MODELS = ['active', 'frozen', 'random', 'first', 'second', 'surprise', 'biased', 'echo', 'passive', 'both']
PRICE = .01


def dials(seed):
    rng = np.random.default_rng(seed)
    n = B*COUNT+24
    direction = rng.choice([-1, 1], n+1)[(rng.random(n) < 1/192).cumsum()]
    s = rng.uniform(0, 2*np.pi) + np.cumsum(.09*direction)
    turned = s.copy()
    for t in START:
        v = .09*direction[t-1]
        s[t:t+24] = s[t-1] + np.arange(1, 25)*v
        turned[t:t+24] = s[t-1] - np.arange(1, 25)*v
    return circ(s), circ(turned), [prior.stack(10*seed+k, s, turned, fork_block=20) for k in (0, 1)]


def motion(seed):
    rng = np.random.default_rng(seed)
    accel = rng.normal(0, .025, (N, 2))
    x = np.zeros((N, 2))
    v = np.zeros(2)
    for i in range(1, N):
        v = .94*v-.004*x[i-1]+accel[i]
        x[i] = x[i-1]+v
    turned = x.copy()
    for t in START:
        v = x[t-2]-x[t-1]
        for i in range(t, t+24):
            v = .94*v-.004*turned[i-1]+accel[i]
            turned[i] = turned[i-1]+v
    scale = np.sqrt((x[F]**2).mean())
    x /= scale
    turned /= scale
    views = []
    for _ in (0, 1):
        noise = rng.normal(0, .09, x.shape)
        z, a = x+noise, turned+noise
        idx = np.arange(F.start+5, F.stop-H)
        w = ridge(bias(taps(z, idx)), z[idx+H])
        def predict(stream):
            return bias(taps(stream, np.arange(N).clip(5))) @ w
        views.append((z, predict(z), a, predict(a)))
    return x, turned, views


def power(x):
    return np.sum(x*x, axis=-1)


def stream(seed, domain, apparent, private):
    x, alt, (main, side) = (dials if domain == 'dials' else motion)(seed)
    z, y, a, b = main
    q, p, _, r = side
    assert np.array_equal(y[NOW-H], b[NOW-H])
    assert np.all(np.any(y[NOW] != b[NOW], axis=1))
    assert np.all(np.any(p[NOW] != r[NOW], axis=1))
    assert np.array_equal(z[:F.stop], a[:F.stop])
    real = (apparent & ~private)[:, None]
    raw = np.where(apparent[:, None], a[NOW], z[NOW])
    old = y[NOW-H]
    primary = np.where(apparent[:, None], b[NOW], y[NOW])
    mapping = ridge(bias(q[F]), z[F])
    probe = bias(np.where(real, r[NOW], p[NOW])) @ mapping
    base = power(z[F.start+H:F.stop] - y[F.start:F.stop-H]).mean()
    return dict(surprise=np.log1p(power(raw-old)/base), current=raw, old=old, primary=primary,
                probe=probe, later=np.where(real, a[LATER], z[LATER]),
                biased=np.where(apparent[:, None], a[LATER], z[LATER]),
                target=np.where(real, alt[LATER], x[LATER]), reader=ridge(bias(z[F]), x[F]),
                native=power(z[F]).mean(), physical=power(x[F]).mean(), base=base, mapping=mapping)


def policy(data, model):
    learner = Attention()
    actions, values, gains, predictions = [], [], [], []
    for i, s in enumerate(data['surprise']):
        v = learner.estimate(s)
        random = data['coin'][i]
        choice = random if i < 64 or data['explore'][i] else int(v.argmax())
        choice = dict(first=0, second=1, surprise=int(s.argmax()), random=random,
                      passive=-1, both=2).get(model, choice)
        pred = data['primary'][i].copy()
        if choice == 2:
            pred[:] = data['probe'][i]
        elif choice >= 0 and model != 'echo':
            pred[choice] = data['probe'][i, choice]
        actions.append(choice)
        values.append(v)
        predictions.append(pred)
        gain = 0.
        if model in ('active', 'biased', 'echo') or (model == 'frozen' and i < 64):
            k = choice
            teacher = 'biased' if model == 'biased' else 'later'
            gain = learner.update(k, s[k], data['primary'][i, k], pred[k],
                                  data[teacher][i, k], data['native'][k])
        gains.append(gain)
    return np.array(actions), np.stack(values), np.array(gains), np.stack(predictions)


def run(seed, domain):
    rng = np.random.default_rng(seed)
    apparent = rng.random((320, 2)) < .6
    rate = np.tile(rng.permutation([.1, .9]), (320, 1))
    rate[192:] = rate[192:, ::-1].copy()
    private = apparent & (rng.random((320, 2)) < rate)
    channels = [stream(10*seed+k, domain, apparent[:, k], private[:, k]) for k in (0, 1)]
    data = {key:np.stack([a[key] for a in channels], axis=1 if len(np.shape(channels[0][key])) and
                         np.shape(channels[0][key])[0] == 320 else 0) for key in channels[0]}
    data.update(seed=seed, rate=rate, apparent=apparent, private=private,
                coin=rng.integers(2, size=320), explore=rng.random(320) < .1)
    actions, values, gains, predictions = [np.stack(v) for v in zip(*(policy(data, m) for m in MODELS))]
    decoded = np.stack([np.stack([bias(x[:, k]) @ data['reader'][k] for k in (0, 1)], axis=1)
                        for x in predictions])
    data.update(actions=actions, values=values, gains=gains, decoded=decoded)
    return data


if __name__ == '__main__':
    seed = int(sys.argv[1])
    for d in (sys.argv[2:] or DOMAINS):
        assert d in DOMAINS
        np.savez_compressed(BASE/'runs'/f'{seed}_{d}.npz', **run(seed, d))
        print(seed, d, flush=True)
