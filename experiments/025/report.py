"""Offline data and figures from measured returns and matched-prefix replays."""
import json
import numpy as np
from reports.notebook import render,table
from score import BASE,WORLDS,SEEDS,METHODS,PROBE,WINDOWS,load,windows,LENGTH
from run import counterfactual

result=json.loads((BASE/'summary.json').read_text())['results']
diagnostic=json.loads((BASE/'diagnostic.json').read_text())
names=['Event','Local','Late','Direct','Recent','Clock','Informed time','Original reader','Copy']
labels=['All ticks','All changes','Late A','Late B','First A','First B','All returns','Contradictions','Next ordinary']


def thumb():
    parts=['''<svg xmlns="http://www.w3.org/2000/svg" width="556" height="307" viewBox="0 0 556 307" role="img">
<title>Error saved against copying, comparing the first return with the full stream and the one-tick timing diagnostic.</title>
<rect width="556" height="307" rx="7" fill="#eef3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38">
<text x="18" y="30" font-size="20" font-weight="bold">How much error did memory save?</text>
<rect x="19" y="48" width="14" height="14" fill="#006e6a"/><text x="41" y="61">Tones</text><rect x="133" y="48" width="14" height="14" fill="#ae4727"/><text x="155" y="61">Paths</text>''']
    for tick in (0,25,50,75,100):
        x=183+tick*2.9
        parts.append(f'<path d="M{x} 77V270" stroke="#c8d5ce"/><text x="{x}" y="291" text-anchor="middle">{tick}%</text>')
    for i,(label,k) in enumerate([('First A return',4),('All changes',1),('All ticks',0),('One tick early*',9)]):
        y=80+49*i
        parts.append(f'<text x="18" y="{y+23}">{label}</text>')
        for j,d in enumerate(WORLDS):
            val=diagnostic[d]['mean'][k][0]
            color=['#006e6a','#ae4727'][j]
            parts.append(f'<rect x="183" y="{y+19*j}" width="{290*val}" height="15" fill="{color}"/><text x="540" y="{y+19*j+13}" text-anchor="end">{val:.1%}</text>')
    return ''.join(parts)+'</g></svg>'


def examples(a):
    error=((a['pred'][:,0]-a['x'][1:])**2).mean(1)
    def worst(ids):
        return int(ids[error[a['starts'][ids,5]-1].argmax()])
    normal=(~a['odd'])&(np.arange(len(a['odd']))>=LENGTH)
    selected=[*PROBE,worst(np.flatnonzero(a['odd'])),worst(np.flatnonzero(normal))]
    for j,i in enumerate(selected):
        starts=a['starts'][i]
        begin,t=map(int,[starts[0],starts[-1]-1])
        k=np.searchsorted(a['due'],t)
        due=bool(k<len(a['due']) and a['due'][k]==t)
        source,updated,slot=-1,-1,-1
        if due:
            idx=a['positions'][k]
            source=int(a['source'][idx])
            slot=int(a['slots'][idx])
            if source>=0:
                updated=int(a['times'][np.searchsorted(a['times'],source)+1])
        pulse=a['times'][(a['times']>=begin)&(a['times']<=t)]-begin
        cf=None
        if j<len(PROBE):
            alt=counterfactual(a,i)
            cf=dict(x=alt[begin:t+1].tolist(),target=alt[t+1].tolist(),pred=a['cf'][j].tolist())
        yield dict(seq=int(i)+1,time=t,begin=begin,regime='AB'[(i//LENGTH)%2],source=source,updated=updated,
                   slot=slot,due=due,x=a['x'][begin:t+1].tolist(),pulse=pulse.tolist(),
                   target=a['x'][t+1].tolist(),pred=a['pred'][t].tolist(),early=a['pred'][t-1,0].tolist(),
                   incoming=a['down'][t,0].tolist(),fast=a['fast'][t].tolist(),coef=a['coeff'][t//128,0].tolist(),
                   cf=cf,old=bool(j<len(PROBE) and 0<=updated<a['starts'][i-LENGTH,0]))


def pct(x):
    return '—' if x is None else f'{x:.1%}'


scores,intervals,checks,diagnoses,costs,counts=[],[],[],[],[],[]
samples={}
for d,r in result.items():
    samples[d]={s:list(examples(load(s,d))) for s in SEEDS}
    m=r['means']
    for j,name in enumerate(names):
        scores.append([d,name]+[pct(row[j]) for row in m['saved']])
    for j,name in enumerate(labels):
        counts.append([d,name,int(np.array(r['rows']['counts'])[:,j].sum()),f"{m['loss'][j][0]:.4f}",f"{m['loss'][j][-1]:.4f}"])
    for k,v in r['diffs'].items():
        label='All · '+k[6:].title() if k.startswith('whole ') else 'First A · '+names[METHODS.index(k)]
        intervals.append([d,label]+[f'{100*b:+.2f}' for b in v])
    checks.append([d,r['wins'],pct(m['saved'][4][7]),int(np.sum(r['rows']['direction'])),int(np.sum(r['rows']['retained'])),
                   'Pass' if r['passed'] else 'Miss'])
    ch=m['charges']
    costs.append([d]+[f'{v:,.0f}' for v in ch[:3]]+[pct(v) for v in ch[3:6]]+[f'{v:,.0f}' for v in ch[6:]])
    for k in (4,0,7,9):
        row=diagnostic[d]
        diagnoses.append([d,(labels+['One tick early'])[k]]+[pct(v) for v in row['mean'][k]]+
                          [f"{100*row['change'][k]:+.2f} [{100*row['interval'][k][0]:+.2f}, {100*row['interval'][k][1]:+.2f}]"])
render(BASE,thumb(),dict(names=names,records=samples),
       scores=table(['World','Predictor',*labels],scores),
       raw=table(['World','Window','Forecasts','Event MSE','Copy MSE'],counts),
       comparisons=table(['World','Event minus','Points','Lower','Upper'],intervals),
       checks=table(['World','Positive / 20','Original saved','Right direction / 140','Before B / 80','Verdict'],checks),
       costs=table(['World','Ticks','Detected','Due','Recall','Precision','Timed','Fast searches¹','Event searches¹','Direct searches¹'],costs),
       diagnoses=table(['World','Window','Both banks','Event bank only','Fixed gain 1','Fast contribution, points'],diagnoses))
