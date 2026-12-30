"""Offline paired comparisons from saved transfer and intervention records."""
import json
import numpy as np
from reports.notebook import render,table
from run import BASE,SEEDS,METHODS,LOCAL,TRAIN
from score import load,KEYS
from diagnose import compress
from run import world

names=['Weighted','Hard choice','First reader','Direct','Tensor','Recall','Displaced','Value','Local','Informed']
labels=['Pitch → pitch','Pitch → motion','Motion → pitch','Motion → motion']
results=json.loads((BASE/'summary.json').read_text())['results']
diag=json.loads((BASE/'diagnostic.json').read_text())
stats=list(results.values())
assert all(a['passed'] for a in stats)


def interval(v):
    m,lo,hi=np.array(v)*100
    return f'{m:+.2f} ({lo:+.2f}, {hi:+.2f})'


def grid(rows):
    return table(['Measurement',*labels],rows)


def row(n,k,i=0):
    return [n,*[f"{a['mean'][k][i]:.2%}" for a in stats]]


def num(n,k,i=0):
    return [n,*[f"{a['mean'][k][i]:.4f}" for a in stats]]


primary=grid([row(n,'held',j) for j,n in enumerate(names)]+[num('Local MSE','mse',LOCAL),
             ['Higher error than Local',*[round(r['mean']['losses']*20) for r in stats]]])
gaps=grid([['Minus '+names[j],*[interval(a['gaps'][k]) for a in stats]]
           for j,k in enumerate(METHODS) if j])
controls=grid([row('Seen cues','seen'),row('Unseen cues','held'),row('One position','single'),
               row('Split · Weighted','split'),row('Split · Hard choice','split',1),
               row('Swapped rule','swapped'),row('First reader','held',2)])
mse=grid([[n,*[f"{a['split'][j]:.4f}" for a in diag.values()]] for j,n in enumerate(names)])
edits=grid([num('One · mean change','one'),num('One · absolute error','one_err'),
            num('Split · mean change','half'),num('Split · absolute error','half_err'),
            num('Unused · absolute change','unused')]+
           [num(names[i]+' · split error','half_err',i) for i in [1,4,5,8]])
compact=grid([row('Weighted','held'),row('Tensor','held',4),
              ['Compressed Tensor',*[f"{v['held'][-1]:.2%}" for v in diag.values()]],
              ['Compressed minus Weighted',*[interval(v['gap']) for v in diag.values()]]])
times=table(['Teacher','Block 2','Blocks 8–9','Frozen · unseen','First reader · unseen'],
            [[k,*[f"{a['mean'][j][i]:.2%}" for j,i in [('early',0),('late',0),('held',0),('held',2)]]]
             for k,a in [('Pitch',stats[0]),('Motion',stats[3])]])

svg=['''<svg xmlns="http://www.w3.org/2000/svg" width="610" height="261" viewBox="0 0 610 261" role="img">
<title>How far does the forecast move when one earlier observation changes by one unit?</title>
<rect width="610" height="261" rx="7" fill="#f0f5f2"/><g font-family="Helvetica,Arial,sans-serif" fill="#122e38">
<text x="16" y="28" font-size="18" font-weight="bold">A one-unit change in an earlier observation</text>
<g font-size="15"><rect x="16" y="44" width="17" height="13" fill="#006e6a"/><text x="40" y="56">Pitch → motion</text>
<rect x="184" y="44" width="17" height="13" fill="#965025"/><text x="208" y="56">Motion → pitch</text>
<path d="M398 41v19" stroke="#122e38" stroke-width="2" stroke-dasharray="4 2"/><text x="409" y="56">Expected effect</text>''']
for j,(label,k,target) in enumerate([('Only contributor','one',1),('One of two','half',.5),('Unused','unused',0)]):
    y=73+59*j
    svg.append(f'<text x="16" y="{y+26}">{label}</text>')
    for i,c in enumerate(['#006e6a','#965025']):
        v=stats[i+1]['mean'][k][0]
        yy=y+20*i
        svg.append(f'<rect x="150" y="{yy}" width="357" height="15" fill="#dce6e3"/><rect x="150" y="{yy}" width="{v*357}" height="15" fill="{c}"/><text x="581" y="{yy+14}" text-anchor="end">{v:.3f}</text>')
    svg.append(f'<path d="M{150+target*357} {y-4}v43" stroke="#122e38" stroke-width="2" stroke-dasharray="4 2"/>')
svg.append('</g></g></svg>')

records={}
for t,d in KEYS:
    records[t+'_'+d]={}
    for s in SEEDS:
        a=load(s,t,d)
        h=np.flatnonzero(a['odd'])
        one=a['votes'][h,0]==a['votes'][h,1]
        error=((a['pred'][h]-a['target'][h,None])**2).mean(2)
        cases=[]
        compressed,_=compress(a,world(s)['cue'])
        for ids in [np.where(one)[0],np.where(~one)[0]]:
            gain=error[ids,LOCAL]-error[ids,0]
            for k in (ids[0],ids[gain.argmax()],ids[gain.argmin()]):
                j=h[k]
                examples=np.concatenate((a['pred'][None,j],a['edits'][:,k]),axis=0)
                cases.append(dict(tick=int(TRAIN+j),history=a['history'][j].tolist(),pred=examples.tolist(),
                    target=a['target'][j].tolist(),swapped=a['swapped'][j].tolist(),alternate=compressed[j].tolist(),
                    step=a['step'][j].tolist(),relevant=int(a['votes'][j,0]),unused=int(a['unused'][j]),
                    true=a['ref'][j].tolist(),weight=a['weights'][j,0].tolist(),msg=a['z'][j,0].tolist(),
                    cue=a['cue'][j].tolist()))
        records[t+'_'+d][s]=cases
render(BASE,''.join(svg),dict(records=records,names=names),primary=primary,gaps=gaps,controls=controls,
       mse=mse,edits=edits,compact=compact,times=times)
