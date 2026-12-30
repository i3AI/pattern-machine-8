from reports.notebook import bars,table,render
from score import load,summarize
from run import BASE,DOMAINS,MODELS,CASES
labels=['Average','Equal vote','Weights alone','Weighted vote','Known sources']
names=dict(clean='Stable',turn='World turns',copies='Five copies wrong',single='One other wrong',echo='Two sources wrong')
domains=dict(dials='Four dials',motion='Inertial motion')
data={d:load(d) for d in DOMAINS}
result={d:summarize(v) for d,v in data.items()}
assert all(v['pass'] for v in result.values())
def scores(d,when):
    return table(['Event',*labels],[[names[c],*[f'{v:.3f}' for v in result[d][c][when]]] for c in CASES])
plot=bars('Total vote held by five copies of one signal',
    [('Equal votes',5/7,'#b84425'),('Dials',result['dials']['mean_mass'],'#006e6a'),
     ('Inertial motion',result['motion']['mean_mass'],'#006e6a'),('Known sources',1/3,'#6f898d')],percent=True)
for runs in data.values():
    for rec in runs.values():
        rec.pop('cov')
        for c in rec['cases'].values():
            for m in c['models'].values():
                m.pop('early')
render(BASE,plot,dict(runs=data,names=names,domains=domains,labels=dict(zip(MODELS,labels))),
       dials=scores('dials','later'),motion=scores('motion','later'),
       earlier=''.join('<h3>'+domains[d]+'</h3>'+scores(d,'early') for d in DOMAINS))
