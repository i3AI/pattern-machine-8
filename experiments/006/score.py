import json
import numpy as np
from run import BASE, DOMAINS, MODELS, PRICE, power

SEEDS = range(80600, 80620)
WINDOWS = dict(warm=slice(0, 64), before=slice(64, 192), early=slice(192, 256),
               late=slice(256, 320), total=slice(64, 320))


def load(seed, d):
    with np.load(BASE/'runs'/f'{seed}_{d}.npz') as file:
        return dict(file)


def interval(x):
    samples = np.random.default_rng(806).choice(x, (20000, len(x))).mean(1)
    return [x.mean(), *np.quantile(samples, [.025, .975])]


def losses(data):
    raw = (power(data['decoded'] - data['target']) / data['physical']).mean(-1)
    count = (data['actions'] >= 0).astype(int) + (data['actions'] == 2)
    return raw, raw+PRICE*count


def summarize(domain):
    archive = [load(seed, domain) for seed in SEEDS]
    error, paid = [np.stack(v) for v in zip(*(losses(r) for r in archive))]
    picks = np.stack([r['actions'] == np.argmax(r['rate'], axis=1) for r in archive])
    out = {}
    for name, sl in WINDOWS.items():
        x = paid[:, :, sl].mean(-1)
        diffs = {m:interval(x[:, j]-x[:, 0]) for j, m in enumerate(MODELS)}
        diffs['fixed'] = interval(x[:, 3:5].min(1)-x[:, 0])
        out[name] = dict(error=error[:, :, sl].mean((0, 2)).tolist(), score=x.mean(0).tolist(),
                         risky=picks[:, :8, sl].mean((0, 2)).tolist(), diff=diffs,
                         losses_to_random=np.array(SEEDS)[x[:, 0] >= x[:, 2]].tolist())
    t = out['total']['diff']
    echo = np.array_equal(error[:, 7], error[:, 8])
    out['pass'] = bool(echo and t['fixed'][1] > 0 and t['random'][1] > 0 and
                       t['surprise'][0] > 0 and out['late']['diff']['frozen'][1] > 0)
    return out


if __name__ == '__main__':
    results = {d:summarize(d) for d in DOMAINS}
    (BASE/'summary.json').write_text(json.dumps(results, indent=2)+'\n')
    for d, r in results.items():
        print(d, r['pass'])
        for window in WINDOWS:
            print(window, np.round(r[window]['score'], 4), np.round(r[window]['risky'][:3], 2))
        print({k:np.round(v,4).tolist() for k, v in r['total']['diff'].items()})
        print('late vs frozen', r['late']['diff']['frozen'])
