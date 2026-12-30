import json
import numpy as np
from run import BASE, MODELS, BLOCKS, B, START, block, bias, taps

SEEDS = range(80700, 80720)
WINDOWS = ('updating', 'late', 'seen', 'held')


def load(seed):
    with np.load(BASE/'runs'/f'{seed}.npz') as data:
        return dict(data)


def decode(r, i):
    ix = block(i)
    local = bias(taps(r['y'], ix)) @ r['baseline']
    messages = r['codes'][i-3].astype(float)/10.5-3.
    preds = [local+bias(z) @ h for z,h in zip(messages, r['heads'])]
    return np.stack([*preds, r['full_outputs'][i-3], local])


def interval(x):
    draws = np.random.default_rng(807).choice(x,(20000,len(x))).mean(1)
    return [x.mean(), *np.quantile(draws, [.025,.975])]


def summarize():
    scores, history, counts = [], [], []
    for s in SEEDS:
        with np.load(BASE/'runs'/f'{s}.npz') as a:
            m = a['mse']
            mse = np.stack([m[:-1].mean(0),m[-3:-1].mean(0),*a['test_mse']])
            scores.append(1-mse/mse[:, -1:])
            history.append(1-m/m[:, -1:])
            counts.append(int((a['rel'][block(11)] == a['missing']).sum()))
    out = dict(trajectory=np.mean(history, axis=0).tolist(), counts=counts)
    passed = True
    for w, values in zip(WINDOWS, np.stack(scores).transpose(1,0,2)):
        ci = {m:interval(values[:,0]-values[:,k]) for k,m in enumerate(MODELS)}
        positive = values[:,0] > 0
        out[w] = dict(mean=values.mean(0).tolist(), diff=ci,
                      failures=np.array(SEEDS)[~positive].tolist())
        if w != 'updating':
            passed &= (values[:,0].mean()>.3 and positive.sum()>=16 and
                       all(ci[m][1] > 0 for m in ('self','peer','instant','shift')))
    late = out['late']['diff']
    out['qualifies'] = bool(passed)
    out['retain_shadow'] = bool(passed and late['actual'][1]>0 and late['frozen'][0]>=-.05)
    return out


if __name__ == '__main__':
    result = summarize()
    (BASE/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(MODELS)
    for k in WINDOWS:
        a = result[k]
        print(k, np.round(a['mean'],4), a['failures'])
    print('trajectory',np.round(result['trajectory'],3))
    print('qualifies',result['qualifies'],'retain',result['retain_shadow'])
