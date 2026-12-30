from reports.notebook import bars, render, table
from score import load, losses, summarize, SEEDS
from run import BASE, DOMAINS, MODELS
import numpy as np

labels = ['Learned', 'Frozen', 'Random', 'Always A', 'Always B', 'Surprise',
          'Persistent fault', 'Echo', 'No probe', 'Both probes']
names = ['Dials', 'Motion']
summary = [summarize(d) for d in DOMAINS]
assert [v['pass'] for v in summary] == [True, False]
runs = {}
for d in DOMAINS:
    runs[d] = {}
    for seed in SEEDS:
        a = load(seed, d)
        raw, paid = losses(a)
        # Every action either uses the primary or the independent forecast per channel.
        # The two reference policies therefore encode all decoded outcomes exactly.
        runs[d][seed] = dict(s=a['surprise'].tolist(), v=a['values'][0].tolist(),
                             action=a['actions'].T.tolist(), paid=paid.T.tolist(),
                             target=a['target'].tolist(), passive=a['decoded'][8].tolist(),
                             inspected=a['decoded'][9].tolist(), risky=np.argmax(a['rate'], axis=1).tolist(),
                             cause=(a['apparent'].astype(int)+a['private']).tolist(),
                             explore=(a['explore'] | (np.arange(320)<64)).tolist(),
                             gain=a['gains'][0].tolist(), current=a['current'].tolist(),
                             old=a['old'].tolist())

def values(items):
    return [f'{v:.3f}' for v in items]

def interval(v):
    return f'{v[0]:.4f} ({v[1]:.4f} to {v[2]:.4f})'

scores = table(['Method','Requests','Dials · error','Dials · paid','Motion · error','Motion · paid'],
               [[label,(0 if i==8 else 2 if i==9 else 1),
                 *values(r['total'][k][i] for r in summary for k in ('error','score'))]
                for i,label in enumerate(labels)])
epochs = table(['Domain','Method','Explore','Before swap','First 64','Final 64'],
               [[domain,labels[i],*values(r[w]['score'][i] for w in ('warm','before','early','late'))]
                for domain,r in zip(names,summary) for i in (0,1,5,6)])
ci = table(['Gain over','Dials','Motion'], [[label,*[interval(r[w]['diff'][m]) for r in summary]]
           for m,label,w in [('fixed','Best fixed in hindsight','total'),('random','Random','total'),
                              ('surprise','Surprise','total'),('frozen','Frozen · final 64','late')]])
plot = bars('Cost including one observation per trial', [
    (d+' · '+labels[i].lower(),r['total']['score'][i], '#006e6a' if i==0 else '#b84425')
    for d,r in zip(names,summary) for i in (0,5)],maximum=.4)
render(BASE,plot,dict(runs=runs,labels=labels),scores=scores,epochs=epochs,ci=ci)
