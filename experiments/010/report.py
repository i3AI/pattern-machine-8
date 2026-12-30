from reports.notebook import bars, table, render
from run import BASE, SIZES, TEST, SEARCH, SCREEN
from score import load, summarize, saved, SEEDS
import numpy as np

names = ['Pooled search','Random pairs','All pairs','Given pair','Old link','Receiver alone']
results = [summarize(k) for k in SIZES]
assert [a['pass'] for a in results]==[True,True,False]
rows = {}
for k,r in zip(SIZES,results):
    rows[k]={}
    for s in SEEDS:
        a=load(s,k)
        item=dict(pair=a['pair'].tolist(),lag=int(a['lag']),target=a['target'][TEST//32::4].tolist(),
                  obs=a['observation'][TEST//32::4].tolist())
        for c in ('present','absent'):
            q={key[len(c)+1:]:v for key,v in a.items() if key.startswith(c+'_')}
            if c=='present':
                assert (q['proposals'][0,0]==a['pair'][0])==bool(q['accept_0'])
            row = dict(pairs=q['proposals'].tolist(),inputs=q['inputs'][:,TEST//32::4].tolist(),
                       pred=q['predictions'][:,TEST//32::4].tolist(),saving=saved(q['mse'][1]).tolist(),
                       gain=[float(q[f'gain_{j}']) for j in range(4)],
                       accept=[bool(q[f'accept_{j}']) for j in range(4)])
            for key in ['first','second']:
                v=q[key].max(1)
                row[key]=v.tolist()
                row[key+'_rank']=(np.argsort(np.argsort(-v))+1).tolist()
            item[c]=row
        rows[k][s]=item

def gains(window):
    return table(['Method','16 inputs','64 inputs','256 inputs'],
                 [[name,*[f"{r['present']['mean'][window][j]:.1%}" for r in results]]
                  for j,name in enumerate(names)])

def interval(v):
    m,lo,hi=np.array(v)*100
    return f'{m:.2f} ({lo:.2f} to {hi:.2f})'

stats = table(['Inputs','Gain over random pairs','Gain over old link','Share of exhaustive gain'],
              [[k,interval(r['present']['vs_sparse']),interval(r['present']['increment']),
                f"{r['present']['increment'][0]/r['present']['exhaustive'][0]:.1%}"]
               for k,r in zip(SIZES,results)])
cost = table(['Inputs','Pool','Random pairs','All pairs','Pool time','All-pairs time'],
             [[k,*[f'{n:,}' for n in r['comparisons']],*[f'{t*1e3:.2f} ms' for t in r['seconds']]]
              for k,r in zip(SIZES,results)])
plot=bars('Correct pair found and admitted',
          [(f'{k} inputs',r['success'][0]/20,'#006e6a' if r['pass'] else '#b84425')
           for k,r in zip(SIZES,results)],percent=True)
render(BASE,plot,dict(names=names,runs=rows,failed=results[-1]['failed']),
       gains=gains(1),combined=gains(2),stats=stats,cost=cost)
