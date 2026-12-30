from run import *
from diagnose import terms
from reports.notebook import table,render
import json

r=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
def pct(x):return f'{100*x:.2f}%'
def ci(v):return f'{100*v[0]:.2f} [{100*v[1]:.2f}, {100*v[2]:.2f}]'
def metric(k,m=0,order=0):
    return [r[c]['average'][k][order][m] for c in CASES]
def row(label,values):
    return [label,*map(pct,values)]
colors=['#006e6a','#b84425']
def svg(title,sub,ht=326):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="{ht}" viewBox="0 0 520 {ht}" role="img"><title>{title}</title><rect width="520" height="{ht}" rx="9" fill="#eef3ef"/><g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="16"><text x="17" y="30" font-size="20" font-weight="bold">{title}</text><text x="17" y="56">{sub}</text>'''
def close(s):
    for i,c in enumerate(CASES):
        x=110+169*i
        s+=f'<rect x="{x}" y="301" height="12" width="22" fill="{colors[i]}"/><text x="{x+30}" y="313">{c}</text>'
    return s+'</g></svg>'
s=svg('Which contacts help?','Squared error saved over private history')
for i in range(5):
    x=108+84*i
    s+=f'<path d="M{x} 76V263" stroke="#bdcfc9"/><text x="{x}" y="284" text-anchor="middle">{20*i}%</text>'
for j,m in enumerate([0,1,2,5]):
    y=80+j*46
    s+=f'<text x="14" y="{y+24}">{METHODS[m]}</text>'
    for k,c in enumerate(CASES):
        v,l,h=r[c]['lifetime'][0][m]
        b=y+19*k
        s+=f'<rect x="108" y="{b}" width="{420*v}" height="14" fill="{colors[k]}"/><path d="M{108+l*420} {b+7}H{108+h*420}m0 -4v8M{108+l*420} {b+3}v8" stroke="#122e38" stroke-width="2"/><text x="{118+h*420}" y="{b+13}">{v:.1%}</text>'
thumb=close(s)
s=svg('Finding the two physical neighbors','Share of neighbors in each learned set of three')
for i in range(3):
    y=250-82*i
    s+=f'<path d="M62 {y}H488" stroke="#bdcfc9"/><text x="55" y="{y+5}" text-anchor="end">{i*50}%</text>'
for t in (0,32,64,96,128):
    x=62+t*426/128
    s+=f'<text x="{x}" y="275" text-anchor="middle">{t}</text>'
    if t in (32,96):s+=f'<path d="M{x} 77V250" stroke="#51666a" stroke-dasharray="4,4"/>'
for i,c in enumerate(CASES):
    points=' '.join(f'{62+(t+.5)*426/128:.2f},{250-v[0]*164:.2f}' for t,v in enumerate(r[c]['average']['neighbors'][0]))
    s+=f'<polyline points="{points}" stroke="{colors[i]}" stroke-width="2" fill="none"/>'
trace=close(s)
life=table(['Forecast','Springs % [95%]','Traffic % [95%]','Springs shuffled','Traffic shuffled'],
           [[m,*[ci(r[c]['lifetime'][0][i]) for c in CASES],*map(pct,metric('life',i,1))] for i,m in enumerate(METHODS)])
phase=table(['Learn compared with Local',*CASES],
    [row('Quarter '+str(i),metric('q'+str(i))) for i in range(1,5)]+
    [row('Last half of quarter '+str(i),metric('late'+str(i))) for i in range(1,5)]+
    [row(label,[r[c]['pooled'][k][0] for c in CASES]) for k,label in zip(('stable32','affected32','stable96','affected96'),
    ('Stable · first changed block','Affected · first changed block','Stable · first restored block','Affected · first restored block'))]+
    [row('Affected · late change',metric('affected')),row('Lock · affected late change',metric('affected',3)),row('Old · final 16 blocks',metric('final',4))])
tests=table(['Registered check',*CASES],[
    row('Geometry ≥5%',metric('life',2)),row('Learn ≥5%',metric('life')),row('Fluctuations ≥3 points',metric('fluctuation')),
    ['Over Fixed · lower bound >0',*[ci(r[c]['intervals']['fixed']) for c in CASES]],
    row('Share of Dense ≥60%',np.array(metric('life'))/metric('life',5)),
    ['Over Copy · lower bound >0',*[ci(r[c]['intervals']['copy']) for c in CASES]],
    ['Order advantage ≥5 points',*[ci(r[c]['intervals']['order']) for c in CASES]],
    row('Shuffle ≥−3%',metric('life',0,1)),
    ['Over Lock · affected late · lower bound >0',*[ci(r[c]['intervals']['lock']) for c in CASES]],
    *[row(k+' · stable >0',[r[c]['pooled']['stable'+str(t)][0] for c in CASES]) for t,k in [(32,'Change'),(96,'Return')]],
    row('Old · final ≥3%',metric('final',4)),['Joint successes ≥16/20',*[f"{len(r[c]['joint'])}/20" for c in CASES]]])
mute=table(['One correction silenced at a time',*CASES],
    [row(n,[diag[c]['all']['mean'][0][j] for c in CASES]) for j,n in enumerate(['All three active','First silenced','Second silenced','Explorer silenced'])]+
    [row(n,[diag[c]['switch']['mean'][0][j] for c in CASES]) for j,n in [(0,'After switches · all'),(3,'After switches · explorer silenced')]])

def samples(a):
    base,delta,y=terms(a)
    d=inputs(a)
    result=[]
    for k in range(2):
        harm=(a['pred'][k,:,:,0]-y[k])**2-(base[k]-y[k])**2
        worst,best=[np.unravel_index(f(harm),harm.shape) for f in (np.argmax,np.argmin)]
        i=np.argsort(a['perm'])[0]
        probes=[(i,t,0) for t in (31,32,80,96,127)]+[(np.argsort(a['perm'])[3],32,0),worst,best]
        group=[]
        for u,t,q in probes:
            links=a['links'][k,u,t].tolist()
            group.append(dict(u=int(u),t=int(t),q=int(q),perm=mapping(a,t).tolist(),links=links,
                x=d[k,t,q:q+4].T.tolist(),y=float(y[k,u,t,q]),pred=a['pred'][k,u,t,:,q].tolist(),
                correction=delta[k,u,t,:,q].tolist(),base=float(base[k,u,t,q])))
        result.append(group)
    return result


if __name__=='__main__':
    payload=dict(names=METHODS,records={c:{str(seed):samples(load(seed,c)) for seed in SEEDS} for c in CASES})
    render(BASE,thumb,payload,trace=trace,life=life,phase=phase,tests=tests,mute=mute)
