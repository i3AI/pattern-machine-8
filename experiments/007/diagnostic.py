"""Descriptive specialist comparison. See DIAGNOSTIC.md."""
import numpy as np
import json
from run import BASE, block, taps, bias, ridge, history, quant, BLOCKS
from score import SEEDS, interval, WINDOWS

ARMS = ('standalone', 'replace', 'add')


def diagnose(r):
    weights = []
    out = {}
    mse, codes = [], []
    for i in range(1, BLOCKS):
        idx = block(i)
        local = bias(taps(r['y'], idx)) @ r['baseline']
        a = bias(history(r['x'], idx))
        target = r['y'][idx+1]
        scale = r['scale'][0]
        if i == 1:
            w = ridge(a, quant((target-local)/scale))
            weights = np.stack([w]*3)
        elif i == 2:
            head = ridge(bias(quant(a @ weights[0])), target-local)
        else:
            z = quant(a @ weights)
            pred = local + np.stack([bias(v) @ head for v in z])
            codes.append(np.rint((z+3)*10.5).astype(np.uint8))
            err = ((pred-target)**2).mean(-1)
            mse.append(err.mean(-1))
            if i < BLOCKS-1:
                for k, base in enumerate([local, pred[1], pred[2]]):
                    dw = ridge(a, quant((target-base)/scale))
                    weights[k] = weights[k]+dw if k==2 else dw
        out[f'weights_{i}'] = weights.copy()
    held = r['rel'][block(11)] == r['missing']
    out.update(head=head, codes=np.stack(codes), mse=np.stack(mse),
               test_mse=np.stack([err[:,mask].mean(-1) for mask in (~held,held)]))
    return out


def summarize():
    scores, trajectory = [], []
    for s in SEEDS:
        with np.load(BASE/'runs'/f'{s}.npz') as r, np.load(BASE/'diagnostics'/f'{s}.npz') as d:
            m = np.column_stack([d['mse'], r['mse'][:,-1]])
            tests = np.column_stack([d['test_mse'], r['test_mse'][:,-1]])
            a = np.stack([m[:-1].mean(0), m[-3:-1].mean(0), *tests])
            scores.append(1-a[:, :3]/a[:, 3:])
            trajectory.append(1-m[:,:3]/m[:,3:])
    report = dict(trajectory=np.mean(trajectory, axis=0).tolist())
    for w, row in zip(WINDOWS, np.stack(scores).transpose(1,0,2)):
        report[w] = dict(mean=row.mean(0).tolist(), vs_shadow=interval(row[:,2]-row[:,0]),
                         vs_replace=interval(row[:,2]-row[:,1]))
    return report


if __name__ == '__main__':
    (BASE/'diagnostics').mkdir(exist_ok=True)
    for seed in SEEDS:
        with np.load(BASE/'runs'/f'{seed}.npz') as rec:
            d = diagnose({k:rec[k] for k in ('x','y','scale','baseline','rel','missing')})
        np.savez_compressed(BASE/'diagnostics'/f'{seed}.npz', **d)
    result = summarize()
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(np.round(result['trajectory'],3))
    print(result['held'])
