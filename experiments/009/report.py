import numpy as np
from reports.notebook import render, table, bars
from score import SEEDS, load, summarize, savings
from run import BASE, CASES, CHANGES, E

titles = ['Symbols','Motion','Interaction']
names = ['Group check','Individual ranking','Locked','Given routes','Local only','Given joint input']
summary = [summarize(c) for c in CASES]
assert [v['pass'] for v in summary]==[True,True,False]
data = {}
for c in CASES:
    rows = {}
    for seed in SEEDS:
        a = load(seed,c)
        if c!='interaction':
            double = ((a['paths'][:,6:]>=0)&(a['order']<2)).sum(axis=2)==2
            assert double[1].all() and not double[0].any()
        # Four matched origins per epoch, spanning both sides of each switch.
        sample = np.arange(0,36*32,8)
        rows[seed] = dict(lag=int(a['lag']),order=a['order'].tolist(),
                          active=(a['paths']>=0).astype(int).tolist(),probe=a['probes'].tolist(),
                          scores=[savings(a,j*E,(j+1)*E).tolist() for j in range(36)],
                          predictions=a['predictions'][:,sample].tolist(),
                          target=a['target'][sample].tolist(), observation=a['observation'][sample].tolist(),
                          inputs=a['inputs'][:,sample].tolist())
    data[c]=rows


def score_table(r):
    return table(['Method','Entire run','Epochs 7–36','V active','T returns'],
                 [[names[i], *[f"{r['windows'][k][i]:.1%}" for k in ('whole','established','middle','return_phase')]]
                  for i in range(len(r['windows']['whole']))])


def interval(v):
    m,lo,hi = np.array(v)*100
    return f'{m:.2f} ({lo:.2f} to {hi:.2f})'


ci = table(['Setting','Gain vs locked · V','Gain vs individual · 7–36','Reference retained'],
           [[t, interval(r['vs_locked']), interval(r['vs_marginal']),
             f"{r['windows']['established'][0]/r['windows']['established'][3]:.1%}"]
            for t,r in zip(titles[:2],summary)])
transitions = table(['Setting','Method','First two epochs after V','First two after T returns'],
                    [[t,names[j],*[f"{r['windows'][k][j]:.1%}" for k in ('first_change','second_change')]]
                     for t,r in zip(titles[:2],summary) for j in (0,2,3)])
traffic = table(['Method','Symbols · working','Motion · working','Search','Total · symbols','Total · motion'],
                [[names[j],*[f"{r['production_bits'][j]:.2f}" for r in summary[:2]],
                  f"{summary[0]['search_bits'][j]:.2f}",
                  *[f"{r['production_bits'][j]+r['search_bits'][j]:.2f}" for r in summary[:2]]]
                 for j in range(3)])
thumb = bars('Error saved after the first six epochs',[
    ('Symbols · group',summary[0]['windows']['established'][0],'#006e6a'),
    ('Motion · group',summary[1]['windows']['established'][0],'#006e6a'),
    ('Interaction',0,'#b84425'),
    ('Joint reference',summary[2]['windows']['established'][5],'#617f83')],maximum=.65,percent=True)
render(BASE,thumb,dict(runs=data,names=names,changes=CHANGES),symbols=score_table(summary[0]),
       motion=score_table(summary[1]),interaction=score_table(summary[2]),ci=ci,
       transitions=transitions,traffic=traffic)
