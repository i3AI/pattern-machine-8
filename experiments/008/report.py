import numpy as np
from reports.notebook import bars, table, render
from run import BASE, MODELS, world, block, quant
from score import summarize, saved, SEEDS, load

r = summarize()
assert r['useful'] and not r['prefer_shared'] and r['prefer_separate_whitening']
names = ['Balanced shared','Pooled shared','Frozen shared','Narrow private','Coarse private',
         'Wide private','A only','True signal','Alone']
formats = ['2 × 6','2 × 6','2 × 6','2 × 6','4 × 3','4 × 6','2 × 6','2 × 6 each','None']
data = {}
for seed in SEEDS:
    a = load(seed)
    env = world(seed)
    idx = block(9)[::32]
    data[seed] = dict(lag=int(a['lag']), target=a['target_9'].tolist(), pred=a['forecast_9'].tolist(),
                      savings=saved(a['test']).tolist(), bus=a['bus_9'].tolist(),
                      oracle=quant(env['signal'][:,idx]).tolist(),
                      x=env['x'][idx[:,None]-np.arange(4,-1,-1)].tolist(),
                      y=env['y'][:,idx[:,None]-np.arange(5,-1,-1)].tolist())

def pct(x):
    return '≈0.0%' if 0<abs(x)<.0005 else f'{x:.1%}'

def interval(v):
    x,lo,hi = np.array(v)*100
    return f'{x:.2f} ({lo:.2f} to {hi:.2f})'

scores = table(['Code','Coordinates × bits','A','B','C · common','D · contrast'],
               [[n,formats[j],*[pct(x[j]) for x in r['mean']]] for j,n in enumerate(names)])
over = table(['Code','First · 4','Updating · 4–8','Locked · 9','Final · 10'],
             [[n,pct(r['trajectory'][0][j]),pct(np.mean(r['updating'],axis=0)[j]),
               pct(r['trajectory'][-2][j]),pct(r['trajectory'][-1][j])] for j,n in enumerate(names)])
ci = table(['Balanced minus','Original pair','Common','Contrast'],
           [[names[i],*[interval(r[k][m]) for k in ['original','common','contrast']]]
            for i,m in enumerate(MODELS) if i])
plot = bars('Error saved with the same 12 bits', [
    ('C · shared',r['mean'][2][0],'#006e6a'),('C · coarse',r['mean'][2][4],'#b84425'),
    ('D · shared',max(0,r['mean'][3][0]),'#006e6a'),('D · coarse',r['mean'][3][4],'#b84425')],
    maximum=.65,percent=True)
render(BASE,plot,dict(names=names,runs=data),scores=scores,over=over,ci=ci)
