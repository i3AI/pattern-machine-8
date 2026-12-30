"""Measured figures, exact controls and illustrative windows for offline use."""
import json
import numpy as np
from reports.notebook import render,table
from score import load,measure,LABELS
from run import BASE,SEEDS,DOMAINS,METHODS,AGES,B,N,AMPLITUDE,world

scores=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
names=[name.title() for name in METHODS]+['Informed','Baseline']
readers=['Live','After 6','After 12','After 20']


def thumb():
    values=np.array(scores['motion']['means']['slope'],float)
    parts=['''<svg xmlns="http://www.w3.org/2000/svg" width="540" height="302" viewBox="0 0 540 302" role="img">
<title>Mean response slope on motion for readers saved after block 12. Weight versus Activity.</title>
<rect width="540" height="302" rx="7" fill="#edf3ef"/><g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="16">
<text x="19" y="29" font-weight="bold" font-size="20">Does the reader preserve amplitude?</text>
<text x="19" y="54">Motion · reader saved after block 12 · ideal slope 1</text>
<rect x="19" y="71" width="14" height="14" fill="#006e6a"/><text x="41" y="84">Weight</text>
<rect x="128" y="71" width="14" height="14" fill="#b84425"/><text x="150" y="84">Activity</text>
<path d="M124 96V284" stroke="#596f72" stroke-dasharray="4 3"/>
<text x="324" y="86" text-anchor="middle">1.00</text>''']
    for p,label in enumerate(LABELS[:4]):
        y=98+47*p
        parts.append(f'<text x="18" y="{y+23}">{label}</text>')
        for m,color in enumerate(['#006e6a','#b84425'],1):
            v=values[p,m,2]
            top=y+19*(m-1)
            parts.append(f'<rect x="124" y="{top}" width="{200*v}" height="15" fill="{color}"/><text x="{131+200*v}" y="{top+13}">{v:.2f}</text>')
    for top in range(98,284,47):
        parts.append(f'<path d="M324 {top+15}v4M324 {top+34}v12" stroke="#596f72"/>')
    return ''.join(parts)+'</g></svg>' 


def example(w,a,b,t):
    s=w['train'] if b<N else w['test'][b-N]
    i=b*B+t if b<N else t
    ix=i-np.arange(6)
    pred=a['pred'][:,b,t] if b<N else a['transfer'][:,b-N,t-5]
    return dict(x=s['x'][ix].tolist(),lo=s['lo'][ix].tolist(),hi=s['hi'][i].tolist(),
                group=t+1,target=s['y'][i].tolist(),pred=pred.tolist(),
                informed=s['informed'][i].tolist())


def settings(d,seed):
    a,w=load(seed,d),world(seed,d)
    metrics=measure(a,w)
    rows=[]
    for b in range(34):
        if b<N:
            p=a['pred'][:,b,5:]
            y=w['train']['y'][b*B+5:(b+1)*B]
        else:
            p=a['transfer'][:,b-N]
            y=w['test'][b-N]['y'][5:]
        loss=((p[1,:,0]-y)**2-y**2).mean(1)
        rows.append([example(w,a,b,t) for t in (5,int(loss.argmax())+5)])
    twin=example(w,a,12,w['first'])
    twin['alternate']=w['twin'][w['first']].tolist()
    sequence=np.concatenate([metrics['trace'],metrics['saved'][-2:]])
    return dict(items=rows,twin=twin,trace=np.nan_to_num(sequence).tolist())


def pct(v):
    return '—' if np.isnan(v) else f'{v:.1%}'


def ci(v):
    return f'{v[0]*100:+.1f} [{v[1]*100:+.1f}, {v[2]*100:+.1f}]'


savings,slopes,contrasts,checks,first,twins,diagnosis=[],[],[],[],[],[],[]
records={}
for d,r in scores.items():
    means=r['means']
    diagrow=diag[d]
    records[d]={s:settings(d,s) for s in SEEDS}
    for i,name in enumerate(names[:-1]):
        label=[d,name]
        for j,reader in enumerate(readers):
            savings.append(label+[reader]+[pct(v) for v in np.array(means['saved'],float)[:,i,j]])
        if i==5:
            continue
        c=r['comparisons'][METHODS[i]]
        for j in [0,2]:
            slopes.append(label+[readers[j]]+[f'{v:.3f}' for v in np.array(means['slope'])[:,i,j]]+
                          [f"{means['change'][i][j]:.3f}"])
        twins.append(label+[f'{v:.3f}' for v in np.array(means['twin'])[:,i]])
        first.append(label+[pct(v) for v in np.array(means['trace'],float)[[6,12,16,20,28],i,0]]+
                     [pct(v) for v in means['pooled'][i][:2]]+[c['wins']])
        if i<2:
            contrasts.append(label+[ci(c['diff'][k]) for k in ('activity','freeze','free','live')])
            checks.append(label+['Pass' if c['passed'] else 'Miss',
                                ', '.join(k for k,v in c['gates'].items() if not v) or '—',
                                ', '.join(map(str,c['failed'])) or '—'])
        for j in range(3):
            m=diagrow['means']
            diagnosis.append(label+[readers[j+1],pct(m['first'][i][j]),pct(m['last'][i][j]),
                                     pct(m['bound'][i][j]),f"{m['cos'][i][j]:.3f}",
                                     diagrow['started'][i][j],diagrow['kept'][i][j]])
head=['Train','Policy']
render(BASE,thumb(),dict(records=records,methods=names,readers=readers,amp=[*AMPLITUDE,1.,1.75]),
       savings=table(head+['Reader']+LABELS,savings),
       slopes=table(head+['Reader']+LABELS+['Change error'],slopes),
       first=table(head+['7','13','17','21','29','Live 7–32','After 6 on 7–32','All positive / 20'],first),
       twins=table(head+['Physical jump','Sensor jump'],twins),
       contrasts=table(head+['vs Activity','vs Freeze','vs Free','Live vs Free'],contrasts),
       checks=table(head+['Verdict','Missed checks','All-positive failures'],checks),
       diagnosis=table(head+['Reader','First','Transfer','Upper bound','|Cosine|','First ≥30%','Kept ≥30%'],diagnosis))
