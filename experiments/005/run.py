"""PYTHONPATH=. python3 experiments/005/run.py SEED"""
from importlib import import_module
from itertools import combinations_with_replacement
from pathlib import Path
import sys
import numpy as np
from pm8.completion import Completion
from pm8.world import B, make
from pm8.unit import Unit, H, features, quant, bias, ridge

prior = import_module('experiments.003.run')
BASE = Path(__file__).resolve().parent
F, V, STOP = prior.FIT, prior.CAL, prior.LIMIT
GAPS = prior.EVENTS[:, None] + np.arange(64)
CASES = ['straight', 'turn', 'false']
MODELS = ['inverse', 'intact', 'left', 'context', 'linear', 'hold', 'delay', 'direct', 'lower2', 'lower3']


def stack(seed, phase, alternate=None):
    x, _, ports, truth = make(seed, 'ordered', observed_phase=phase)
    units = [Unit('anchor') for _ in range(3)]

    def emit(data, sl, learn=False):
        z = []
        for k, u in enumerate(units):
            a = data[sl, [0, 1] if k == 0 else [3, 2]].reshape(-1, 8) if k < 2 else z[0]
            p = ports(k, sl, data[sl, 2-k] if k < 2 else z[1])
            current, pred = u.emit(a, p)
            z.append(current)
            if learn:
                u.update(a, p)
        return np.stack([*z, pred])

    parts = [emit(x, slice(j*B, (j+1)*B), True) for j in range(20)]
    parts.append(emit(x, V))
    saved = [u.last.copy() for u in units]
    test = slice(V.stop, STOP)
    levels = np.concatenate([*parts, emit(x, test)], axis=1)
    if alternate is None:
        return levels[2]
    for u, last in zip(units, saved):
        u.last = last
    fork, _, _, targets = make(seed, 'ordered', observed_phase=alternate)
    changed = np.concatenate([*parts, emit(fork, test)], axis=1)
    return (levels, changed), (truth, targets), ports, units[2]


def design(a, degree):
    if degree == 1:
        return bias(a)
    if degree == 2:
        return bias(features(a))
    i, j, k = np.array(list(combinations_with_replacement(range(a.shape[1]), 3))).T
    return bias(np.column_stack([features(a), a[:, i]*a[:, j]*a[:, k]]))


def run(seed):
    phase, alt = prior.phases(seed)
    local, truth, ports, upper = stack(10*seed, phase, alt)
    source, _, _, _ = stack(10*seed+1, phase, alt)
    distractors = [stack(10*seed+j, prior.phases(10*seed+j+2)[0]) for j in (2, 3)]
    order = np.random.default_rng(seed+100000).permutation(3)
    peers = [np.stack([s[2], *distractors])[order] for s in source]
    left, right, parent, _ = local[0]
    inv = Completion(left[F], right[F], parent[F], peers[0][:, F])
    inv.select(peers[0][:, V], parent[V])
    readers = np.stack([ridge(bias(z[F]), target[F])
                        for z, target in zip((right, parent), truth[0][1:])])
    records = dict(peer=int(order.argmin()), selected=inv.pick, costs=inv.cost, readers=readers,
                   route=upper.pick, seed=seed, maps=inv.maps, inverse=inv.inverse)

    def inputs(l, s, raw):
        return [l, s, np.column_stack((l, s)), np.column_stack((l, s)),
                np.column_stack((l, raw)), np.column_stack((l, raw))]

    degrees = [2, 2, 1, 2, 2, 3]
    train = inputs(left[F], inv.context(peers[0][:, F]), np.column_stack(source[0][:2, F]))
    fits = [ridge(design(a, d), right[F]) for a, d in zip(train, degrees)]
    idx = GAPS.ravel()
    for case in CASES:
        real, turned = int(case == 'turn'), int(case != 'straight')
        l, observed, z, ref = local[real]
        now = l[idx]
        peer = peers[turned]
        context = inv.context(peer[:, idx])
        held = np.repeat(z[prior.EVENTS-1], GAPS.shape[1], axis=0)
        delayed = inv.context(peer[:, idx-256])
        raw = np.column_stack(source[turned][:2, idx])
        controls = [quant(design(a, d) @ w) for a, d, w in zip(inputs(now, context, raw), degrees, fits)]
        guesses = np.stack([inv.predict(now, context), observed[idx], *controls[:3],
                            inv.predict(now, held), inv.predict(now, delayed), *controls[3:]])
        predictions = []
        for guess in guesses:
            # Recreate the pre-gap history for each fork, never the hidden right stream.
            pred = []
            for t, fill in zip(prior.EVENTS, guess.reshape(-1, 64, 2)):
                upper.last = z[t-5:t].copy()
                sl = slice(t, t+64)
                pred.append(upper.emit(l[sl], ports(2, sl, fill))[1])
            predictions.append(np.concatenate(pred))
        assert np.allclose(predictions[1], ref[idx])
        target = np.stack([truth[real][1][idx], truth[real][2][idx+H]])
        decoded = np.stack([[bias(a) @ readers[0], bias(p) @ readers[1]]
                            for a, p in zip(guesses, predictions)])
        records[case+'_inputs'] = np.stack([now, context, held, delayed, peer[inv.pick, idx],
                                          raw[:, :2], raw[:, 2:]])
        records[case+'_codes'] = guesses
        records[case+'_outputs'] = decoded
        records[case+'_targets'] = target
    return records


if __name__ == '__main__':
    seed = int(sys.argv[1])
    records = run(seed)
    np.savez_compressed(BASE/'runs'/f'{seed}.npz', **records)
    print(seed, records['peer'], records['selected'], flush=True)
