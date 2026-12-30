import numpy as np
from reports.notebook import render, table, bars
from score import load, summarize, decode, SEEDS, WINDOWS
from run import BASE, SIGNS, MODELS, block, bias, B
import diagnostic

names = ['Unaided error', 'Remaining error', 'Predict self', 'Raw neighbor', 'Frozen sender',
         'Shifted feedback', 'Current only', 'Full features', 'Receiver alone',
         'Direct · unaided', 'Direct · replace', 'Direct · add']
r = summarize()
d = diagnostic.summarize()
assert r['qualifies'] and r['retain_shadow']
def scores(result, which):
    return table(['Learning signal','Updating','Late','Seen','Withheld'],
                 [[label,*[f"{result[w]['mean'][i]:.1%}" for w in WINDOWS]]
                  for i,label in enumerate(which)])

def ci(v):
    m, lo, hi = np.array(v)*100
    return f'{m:.1f} ({lo:.1f} to {hi:.1f})'

pairs = table(['Gain over','Late','Seen','Withheld'],
              [[names[i], *[ci(r[w]['diff'][m]) for w in WINDOWS[1:]]] for i,m in enumerate(MODELS) if i])
plot = bars('Error saved on unseen combinations', [
    (names[i], r['held']['mean'][i], '#006e6a' if i==0 else '#6f898d')
    for i in [2,3,0,7]], maximum=1, percent=True)


def trace():
    y = lambda v: 163-154*v
    x = lambda j: 69+92*j
    parts = ['<svg role="img" viewBox="0 0 860 290" aria-label="Savings after each sender update, stable with unaided error, oscillating with remaining error">',
             '<rect x="762" y="20" width="82" height="230" fill="#f7efe7"/>']
    for v in [-.5,0,.25,.5,.75]:
        parts.append(f'<path d="M58 {y(v)}H844" stroke="{("#708a8a" if v==0 else "#d1ddda")}"/><text x="51" y="{y(v)+5}" text-anchor="end">{v:.0%}</text>')
    for j in range(9):
        parts.append(f'<text x="{x(j)}" y="270" text-anchor="middle">{j+4}</text>')
    for k,color,dash in [(0,'#006e6a','none'),(1,'#b84425','7 4')]:
        points = [(x(j),y(a[k])) for j,a in enumerate(r['trajectory'])]
        pts = ' '.join(f'{a},{b:.2f}' for a,b in points)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3.5" stroke-dasharray="{dash}"/>')
        parts.extend(f'<circle cx="{a}" cy="{b}" r="5" fill="{color}"/>' for a,b in points)
    return ''.join(parts)+'</svg>'

def letter(u):
    return 'ABCD'[int(u[0]<0)*2+int(u[1]<0)]

runs = {}
for seed in SEEDS:
    a = load(seed)
    with np.load(BASE/'diagnostics'/f'{seed}.npz') as archive:
        extra = dict(archive)
    row = dict(lag=int(a['lag']), missing=int(a['missing']), blocks={})
    for i in range(3,12):
        ix = block(i)
        z = a['codes'][i-3].astype(float)/10.5-3.
        direct = extra['codes'][i-3].astype(float)/10.5-3.
        all_codes = np.concatenate([z,np.zeros((2,B,2)),direct])
        pred = decode(a,i)
        pred = np.concatenate([pred, pred[-1]+np.stack([bias(b) @ extra['head'] for b in direct])])
        # Display the first four events of each relation, without ranking their errors.
        examples = []
        for kind in range(4):
            for j in np.flatnonzero(a['rel'][ix]==kind)[:4]:
                tick = ix[j]
                examples.append(dict(offset=int(j),kind=kind,
                    letters=''.join(map(letter,a['symbols'][tick-4:tick+1])),
                    x=a['x'][tick-4:tick+1].tolist(), y=a['y'][tick-5:tick+1].tolist(),
                    target=a['y'][tick+1].tolist(), pred=pred[:,j].tolist(), z=all_codes[:,j].tolist()))
        row['blocks'][i+1] = dict(examples=examples, savings=(1-np.r_[a['mse'][i-3],extra['mse'][i-3]]/a['mse'][i-3,-1]).tolist())
    runs[seed] = row
render(BASE,plot,dict(runs=runs,names=names), main=scores(r,names[:9]), direct=scores(d,names[9:]),
       intervals=pairs, trace=trace(), held_count=f"{sum(r['counts']):,}")
