"""Build an offline record of the predictions and the decisions behind them."""
import json
import numpy as np
from run import BASE,DOMAINS,METHODS,TESTS,SEEDS,prior,weights,SIZE
from diagnose import candidates
from score import load,masks
from reports.notebook import render,table

summary=json.loads((BASE/'summary.json').read_text())['results']
diagnostic=json.loads((BASE/'diagnostic.json').read_text())
names=['Guard','Search','Expect','Instant','Direct','Guarded Direct','Compass','Guarded Compass','Old Guard','Old Search','True lag','Zero']


def thumb():
    rows=['''<svg xmlns="http://www.w3.org/2000/svg" width="550" height="293" viewBox="0 0 550 293" role="img">
<title>First affected response. Mean error saved relative to zero in each transfer direction.</title>
<rect width="550" height="293" rx="7" fill="#eff4f0"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38">
<text x="18" y="29" font-size="20" font-weight="bold">The first outcome after a change</text>
<rect x="18" y="48" width="14" height="14" fill="#006e6a"/><text x="40" y="61">Pitch → motion</text>
<rect x="192" y="48" width="14" height="14" fill="#b84425"/><text x="214" y="61">Motion → pitch</text>
<path d="M270 78V253" stroke="#577779"/>''']
    for i,m in enumerate([1,0,2,6]):
        top=80+i*44
        rows.append(f'<text x="18" y="{top+23}">{names[m]}</text>')
        for j,d in enumerate(DOMAINS):
            v=summary[d]['means'][0][2][m+1]
            y=top+18*j
            rows.append(f'<rect x="{270+205*min(v,0)}" y="{y}" width="{205*abs(v)}" height="14" fill="{["#006e6a","#b84425"][j]}"/><text x="534" y="{y+13}" text-anchor="end">{v:.1%}</text>')
    rows.append('<text x="270" y="273" text-anchor="middle">0%</text><text x="142" y="273">More error</text><text x="322" y="273">Error saved</text></g></svg>')
    return ''.join(rows)


def clips(seed,d):
    a=load(seed,d)
    test=prior.stream(seed,DOMAINS[1-DOMAINS.index(d)],True)
    z,up=candidates(test,a['states'][-1])
    groups=masks(a)
    focus=np.flatnonzero(groups['first'])
    focus=focus[(focus>=14)&(focus<SIZE-15)]
    err=((a['test_pred'][0]-test['y'][:,None])**2).mean(-1)
    gain=focus[(err[focus,1]-err[focus,0]).argmax()]
    loss=focus[(err[focus,0]-err[focus,2]).argmax()]
    for anchor in [focus[0],gain,loss,1024,3072]:
        t=np.arange(anchor-8,anchor+16)
        src=t-a['test_age'][t]
        # Include five preceding decisions so readers can follow delayed effects.
        track=np.arange(t[0]-5,t[-1]+1)
        end=int(test['last'][t[0]]-40)
        def observations(k):
            return a['test_'+k][:,track].tolist()
        yield dict(start=int(t[0]),truth=test['phase'][track].tolist(),source=a['test_age'][t].tolist(),
                   x=test['x'][end:test['last'][t[-1]]+1].tolist(),candidate=z[src].tolist(),
                   upper=up[t].tolist(),high=test['hi'][t].tolist(),first=groups['first'][t].tolist(),
                   jump=groups['switch'][t].tolist(),target=test['y'][t].tolist(),obs=observations('obs'),
                   phase=observations('phase'),cost=observations('cost'),gates=observations('gates'),
                   pred=a['test_pred'][:,t].tolist())


def pct(v):
    return '—' if v is None else f'{v if abs(v)>1e-12 else 0.:.1%}'


def gap(v):
    return f'{100*v[0]:+.1f} [{100*v[1]:+.1f}, {100*v[2]:+.1f}]'


allrows,disruptions,acquisition,decisions,diagnoses,gains,accuracy,checks=[],[],[],[],[],[],[],[]
records={}
for d,r in summary.items():
    records[d]={s:list(clips(s,d)) for s in SEEDS}
    v=r['means'][0]
    for m,name in enumerate(names):
        allrows.append([d,name]+[pct(v[k][1+m]) for k in (1,2,3,4,0)])
    for k,name in enumerate(['All','Switch','First outcome','First 12','Settled']):
        accuracy.append([d,name,f'{v[k][0]:.2f}']+[pct(x) for x in v[k][13:18]])
    for k in (0,3,7,11,15,19,23):
        acquisition.append([d,k+1]+[pct(r['trace'][k][m]) for m in (1,2,3,9,13,15,17)])
    for j,(case,m,label) in enumerate([(1,5,'Unrelated · start'),(1,6,'Unrelated · rest'),(2,8,'Reversal · start'),
                                        (2,9,'Full reversal'),(2,10,'Reversal · rest'),(2,11,'Return · start'),
                                        (2,12,'Return · rest')]):
        row=r['means'][case][m]
        disruptions.append([d,label,pct(row[17]),pct(row[2])]+[gap(z) for z in r['disruption'][j]])
    for key in ('search','instant','guarded direct','expect','compass','guarded compass','old change'):
        label='Old Guard − Old Search' if key=='old change' else 'Guard − '+names[METHODS.index(key)]
        gains.append([d,label,gap(r['diff'][key])])
    checks.append([d,r['wins'],', '.join(map(str,r['failed'])),', '.join(k for k,v in r['gates'].items() if not v)])
    for name,row in zip(diagnostic['readers'],diagnostic['results'][d]['mean']):
        diagnoses.append([d,name.title()]+[pct(x) for x in row])
    weak=[str(s) for s,row in zip(SEEDS,diagnostic['results'][d]['records']) if row['agreement']<.10]
    decisions.append([d,', '.join(weak)])
render(BASE,thumb(),dict(names=names,records=records),
       allrows=table(['Train','Method','At switch','First outcome','First 12','Settled','Overall'],allrows),
       accuracy=table(['Train','Window','Mean n','Guard','Search','Expect','Instant','Guard uses Expect'],accuracy),
       disruptions=table(['Train','Window','Uses Expect','Search saved','Guard Δ','Expect Δ','Guarded Direct Δ','Guarded Compass Δ'],disruptions),
       acquisition=table(['Train','Block','Guard','Search','Expect','Old Guard','Guard exact','Expect exact','Uses Expect'],acquisition),
       comparisons=table(['Train','First affected outcome','Point difference [95% interval]'],gains),
       checks=table(['Train','Wins / 20','Did not beat Search','Missed checks'],checks),
       diagnoses=table(['Train','Reader','Exact at switch','First outcome saved','Overall saved'],diagnoses),
       weak=table(['Train','Under 10% teacher agreement'],decisions))
