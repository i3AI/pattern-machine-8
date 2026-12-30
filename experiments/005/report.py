import numpy as np
from reports.notebook import bars, table, render
from score import summarize, SEEDS
from run import BASE, MODELS, CASES

r = summarize()
assert r['pass'] and not r['wrong']
labels = ['Conditional inverse','Intact','Left only','Context only','Linear pair','Hold parent',
          'Delayed peer','Direct upper','Lower quadratic','Lower cubic']
names = ['Straight','Real turn','False turn']
def scores(key):
    return table(['Method', *[name+' · '+part for name in names for part in ['child','+12']]],
                 [[label, *[f'{v:.3f}' for c in CASES for v in r[c][key][i]]]
                  for i, label in enumerate(labels)])

def fmt(a):
    x, lo, hi = a
    return f'{x:.4f} ({lo:.4f} to {hi:.4f})'

ci = table(['Paired child gain over', *names[:2]],
           [[labels[i], *[fmt(r[c]['improvement'][m]) for c in CASES[:2]]]
            for i,m in enumerate(MODELS) if i])
thumb = bars('Missing child error over 64 ticks', [
    ('Left only', r['straight']['mean'][2][0], '#6f898d'),
    ('Context only', r['straight']['mean'][3][0], '#6f898d'),
    ('Together', r['straight']['mean'][0][0], '#006e6a'),
    ('False turn', r['false']['mean'][0][0], '#b84425')], maximum=2.1)
runs = {}
for seed in SEEDS:
    with np.load(BASE/'runs'/f'{seed}.npz') as rec:
        row = dict(peer=int(rec['peer'])+1, costs=rec['costs'].tolist())
        for c in CASES:
            row[c] = {k:rec[c+'_'+k][..., :192, :].tolist() for k in ('inputs','outputs','targets')}
        runs[seed] = row
render(BASE, thumb, dict(runs=runs, labels=labels), scores=scores('mean'), early=scores('early'), ci=ci)
