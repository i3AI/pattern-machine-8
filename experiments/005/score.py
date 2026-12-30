import json
import numpy as np
from run import BASE, MODELS, CASES

SEEDS = range(80500, 80520)


def interval(x):
    samples = np.random.default_rng(805).choice(x, (20000, len(x))).mean(1)
    return [x.mean(), *np.quantile(samples, [.025, .975])]


def losses(rec, case):
    error = rec[case+'_outputs'] - rec[case+'_targets']
    return (error**2).sum(-1).reshape(len(MODELS), 2, 48, 64)


def summarize():
    wrong = []
    pool = {c: [] for c in CASES}
    for seed in SEEDS:
        with np.load(BASE/'runs'/f'{seed}.npz') as r:
            if r['peer'] != r['selected']:
                wrong.append(seed)
            for c in CASES:
                pool[c].append(losses(r, c))
    result = dict(wrong=wrong)
    passed = len(wrong) <= 4
    for c, arr in pool.items():
        all_ticks = np.stack(arr)
        x = all_ticks.mean(axis=(3, 4))
        diffs = {m:interval(x[:, j, 0]-x[:, 0, 0]) for j, m in enumerate(MODELS[1:], 1)}
        extra = interval(x[:, 0, 1]-x[:, 1, 1])
        bad = (x[:, 0, 0] >= .20) | (x[:, 0, 1]-x[:, 1, 1] >= .15)
        result[c] = dict(mean=x.mean(0).tolist(), early=all_ticks[..., :6].mean(axis=(0, 3, 4)).tolist(),
                         improvement=diffs, excess=extra, child=interval(x[:, 0, 0]),
                         misses=np.array(SEEDS)[bad].tolist())
        if c != 'false':
            passed &= x[:, 0, 0].mean() < .20 and extra[0] < .15 and all(diffs[m][1] > 0 for m in MODELS[2:7])
    result['pass'] = bool(passed)
    return result


if __name__ == '__main__':
    summary = summarize()
    (BASE/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('passed', summary['pass'], 'selection misses', summary['wrong'])
    for c in CASES:
        print(c, summary[c]['misses'], np.round(summary[c]['mean'], 4), summary[c]['excess'])
