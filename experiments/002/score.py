"""Score the preregistered windows and paired lifetime comparisons."""
import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
SEEDS = range(80200,80220)
NAMES = dict(anchor='001 anchor',routing='Fast routing',local='Local tracking',
             feedback='Tracking + feedback',shuffled='Tracking + shuffled prior')
WORLDS = dict(drift='Joint rotation',reverse='One sensor reverses')
STEADY = [(20,24),(34,44),(66,72),(84,96)]
CHANGES = [(24,34),(44,66),(72,84)]


def read(seed,variant):
    return json.loads((BASE/'runs'/f'{seed}_{variant}.json').read_text())


def metrics(r):
    def window(key,period):
        a,b = period
        return np.mean(r[key][a-20:b-20],axis=0)
    pre,route,rotated,returned = [window('future',w) for w in STEADY]
    transitions = [window('future',w) for w in CHANGES]
    stable = all(window('future',w)<=.30 and window('current',w)<=.10 and
                 min(window('correct',w))>=.90 for w in STEADY) and returned-pre<=.10
    c = np.array(r['chunks'])
    outage = c>.35
    longest = max((len(list(g)) for bad,g in groupby(outage) if bad),default=0)
    return dict(motion=c.mean(),outage=outage.mean(),longest=longest*64,
                passed=int(c.mean()<=.35 and outage.mean()<=.1),
                after_turn=r['after_turn'],all=np.mean(r['future']),steady=int(stable),
                transitions=int(max(transitions)<=.35),pre=pre,route=route,
                rotated=rotated,returned=returned,change1=transitions[0],
                change2=transitions[1],change3=transitions[2],
                left=r['motion_route'][0],right=r['motion_route'][1],upper=r['motion_route'][2])


def interval(x):
    means = np.random.default_rng(802).choice(x,(20000,len(x))).mean(1)
    return [np.mean(x),*np.quantile(means,[.025,.975])]


def summarize():
    summary = {}
    rows = []
    for world in WORLDS:
        records = {s:read(s,world) for s in SEEDS}
        results = {a:[metrics(r['arms'][a]) for r in records.values()] for a in NAMES}
        groups = {}
        for a,values in results.items():
            for seed,v in zip(SEEDS,values):
                rows.append(dict(world=world,arm=a,seed=seed,**v))
            groups[a] = {k:np.mean([v[k] for v in values]) for k in values[0]}
            groups[a]['failures'] = [s for s,v in zip(SEEDS,values) if not v['passed']]
            print(world,a,' '.join(f'{k}={groups[a][k]:.5f}' for k in
                  ('motion','outage','longest','passed','after_turn','all','steady','transitions','upper')))
        comparisons = {}
        for a,b,k in [('anchor','local','motion'),('routing','local','motion'),
                      ('local','feedback','motion'),('shuffled','feedback','motion'),
                      ('feedback','local','after_turn')]:
            key = f'{a}-{b}-{k}'
            comparisons[key] = interval([u[k]-v[k] for u,v in zip(results[a],results[b])])
            print(key,np.round(comparisons[key],6))
        summary[world] = dict(groups=groups,comparisons=comparisons,
                              turns=sum(len(r['turns']) for r in records.values()))
    summary['oracle'] = {}
    for order in ['ordered','drift']:
        rec = [read(s,'oracle')[order] for s in SEEDS]
        summary['oracle'][order] = {k:np.mean([r[k] for r in rec]) for k in ['moving','all','correct']}
        summary['oracle'][order]['passed'] = sum(r['moving']<=.35 for r in rec)
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    with (BASE/'seeds.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    summarize()
