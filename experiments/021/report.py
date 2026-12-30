"""Offline figures and matched test examples. No fitting in the report."""
import json
import numpy as np
from score import BASE, DOMAINS, LAWS, SEEDS, BASELINE, load, expected
from reports.notebook import render, table

names=['Routed','Broadcast','Misrouted','Taught','Fixed reader','Early pair','Direct','Baseline','Informed']
labels=['Two blends','Signed upper','Both signed']
summary=json.loads((BASE/'summary.json').read_text())['results']
diag=json.loads((BASE/'diagnostic.json').read_text())


def thumbnail():
    svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 555 320" width="555" height="320" role="img">
<title>Both choices signed. Mean forecast error saved on transfer. Gain adjustment is exploratory.</title>
<rect width="555" height="320" rx="8" fill="#eff4f0"/>
<g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="16">
<text x="20" y="30" font-size="20" font-weight="bold">What can the original reader still use?</text>
<text x="20" y="54">Both signed · transfer savings vs cue-blind baseline</text>''']
    for x in [-50,0,50,100]:
        pos=282+1.86*x
        svg.append(f'<path d="M{pos} 75v210" stroke="{("#678884" if x==0 else "#ccdcd7")}"/><text x="{pos}" y="305" text-anchor="middle">{x}%</text>')
    for i,(t,d) in enumerate([DOMAINS,DOMAINS[::-1]]):
        y=87+110*i
        svg.append(f'<text x="20" y="{y}" font-weight="bold">{t.title()} → {d}</text>')
        for j,(label,k,color) in enumerate([('Early pair',0,'#66838e'),('Fixed reader',1,'#b84425'),('Adjusted*',2,'#a17f37'),('Final pair',4,'#006e6a')]):
            v=100*diag[t][d]['full'][k]
            z=y+j*20
            svg.append(f'<text x="20" y="{z+20}">{label}</text><rect x="{282+1.86*min(0,v)}" y="{z+7}" width="{1.86*abs(v)}" height="14" fill="{color}"/><text x="538" y="{z+20}" text-anchor="end">{v:.1f}%</text>')
    return ''.join(svg)+'</g></svg>'


def samples(a,d):
    pred=a[d+'_pred']
    loss=((pred-a[d+'_target'][:,None])**2).mean(-1)
    delta=loss[:,0]-loss[:,BASELINE]
    indices=[0,delta.argmin(),delta.argmax(),(loss[:,4]-loss[:,5]).argmax()]
    for i in indices:
        g=int(i)+5
        rows=g-np.arange(6)
        def grid(k):
            return a['lows'][k,rows]*a['highs'][k,g,:,None]
        yield dict(tick=g+1,x=a[d+'_x'][rows].tolist(),weight=grid(0).tolist(),
                   truth=grid(-1).tolist(),step=a[d+'_step'][i].tolist(),
                   target=a[d+'_target'][i].tolist(),effect=float(expected(a)[i]),
                   edits=a['edits'][:,i].tolist(),lo=a['lo'][rows].tolist(),hi=a['hi'][g].tolist(),
                   pred=[pred[i].tolist(),*a[d+'_changed'][:,i].tolist()])


def interval(c):
    return f'{100*c[0]:.1f} [{100*c[1]:.1f}, {100*c[2]:.1f}]'


results,controls,learning,effects,calibration=[],[],[],[],[]
records={}
for law,label in zip(LAWS,labels):
    for t in DOMAINS:
        pair=summary[law][t]
        for d in sorted(DOMAINS,key=lambda v:v==t):
            key=law+'_'+t+'_'+d
            runs=records[key]={}
            r=pair['results'][d]
            m=r['mean']
            row=[label,t+' → '+d]
            results.append(row+[f'{k:.1%}' for k in m['saved']])
            controls.append(row+[interval(r['diffs'][k]) for k in ('baseline','broadcast','misrouted','direct')])
            effects.append(row+[f'{v[0]:.3f}' for v in m['error']]+[f"{m['cos'][0]:.3f}",f"{m['abs_cos'][0]:.3f}",len(r['fixed_failed']),int(round(m['bad']*20))])
            if t==d:
                learning.append([label,t]+[f'{m["training"][0][k]:.3f}' for k in (0,3,5,9,15)]+[pair['wins']])
            if law=='both':
                for sub,n in [('full',20),('established',diag[t]['established'])]:
                    values=diag[t][d][sub]
                    calibration.append([t+' → '+d,'All' if sub=='full' else 'Early ≥30%',n]+[f'{v:.1%}' for v in values])
            for j,s in enumerate(SEEDS):
                a=load(s,law,t)
                runs[s]=dict(items=list(samples(a,d)),saved=r['seeds'][j],
                             slope=diag[t]['records'][j]['slope'] if law=='both' else None)
head=['Choices','Train → test']
render(BASE,thumbnail(),dict(names=names,records=records),
       results=table(head+names,results),
       controls=table(head+['vs Baseline','vs Broadcast','vs Misrouted','vs Direct'],controls),
       effects=table(head+['Used','Unused slot','Unused group','Cosine','|Cosine|','Fixed ≤0','Lost forecasts'],effects),
       training=table(['Choices','Train','1','4','6','10','16','Wins / 20'],learning),
       calibration=table(['Train → test','Subset','n','Early','Fixed','Gain ≥0','Any gain','Final'],calibration))
