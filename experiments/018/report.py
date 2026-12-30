"""Generate static measurements and matched, inspectable histories."""
import json
import numpy as np
from reports.notebook import render,table
from run import BASE,DOMAINS,SEEDS,CUT,MODELS
from score import load

names=['Hedge','Plain','Commit','Blend','Direct','Local','Original head']
cases=['Repeat','Brief fault','Sustained fault']
results=json.loads((BASE/'summary.json').read_text())['results']
diag=json.loads((BASE/'diagnostic.json').read_text())
stats=list(results.values())
assert all([k for k,v in r['gates'].items() if not v]==['sustained'] for r in stats)


def pct(x):
    return f'{x:.2%}'


def interval(a):
    m,lo,hi=np.array(a)*100
    return f'{m:+.2f} ({lo:+.2f} to {hi:+.2f})'


def by_case(key):
    return table(['Listener','Signs · repeat','Brief','Sustained','Angles · repeat','Brief','Sustained'],
        [[n,*[pct(row[j]) for r in stats for row in r['mean'][key]]] for j,n in enumerate(names)])


main=table(['Method','Signs','Angles','Hedge minus method · signs','Angles'],
           [[n,*[pct(r['mean']['primary'][i]) for r in stats],
             *[interval(r['gaps'][MODELS[i]]) if i else '—' for r in stats]]
            for i,n in enumerate(names)])
step=table(['Hedge minus Plain','Signs · first','Second','Angles · first','Second'],
           [[n,*[f'{100*(p[0]-p[1]):+.2f}' for r in stats for p in r['mean']['steps'][j]]]
            for j,n in enumerate(cases)])
effects=table(['Hedge minus Plain','Signs','Angles'],
          [[label,*[interval(r['conditional'][k]) for r in stats]]
           for k,label in zip(['repeat','brief','sustained','background'],cases+['Background'])]+
          [['Original head minus Plain',*[interval(r['original']) for r in stats]]])
defer=table(['Delay minus Plain','Primary · 95% interval','Repeat','Brief','Sustained'],
          [[d.title(),interval(r['primary']),*[f'{100*v:+.2f}' for v in r['cases']]] for d,r in diag.items()])
svg=['''<svg xmlns="http://www.w3.org/2000/svg" width="610" height="250" viewBox="0 0 610 250" role="img">
<title>Hedge improves primary savings but loses on sustained faults</title>
<rect width="610" height="250" rx="7" fill="#f0f5f2"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38"><text x="17" y="29" font-weight="bold" font-size="18">Change in error savings versus Plain</text>
<text x="17" y="53" font-size="15">Percentage points · whiskers show paired 95% intervals</text>
<path d="M365 65V224" stroke="#51666a"/><g font-size="15">''']
for i,r in enumerate(stats):
    for j,a in enumerate([r['gaps']['plain'],r['conditional']['sustained']]):
        v,lo,hi=np.array(a)*100
        y=84+i*85+j*33
        label=DOMAINS[i].title()+(' · sustained' if j else ' · all causes')
        color='#b84425' if j else '#006e6a'
        svg.append(f'<text x="16" y="{y+5}">{label}</text><rect x="{365+min(v,0)*4.4}" y="{y-10}" width="{abs(v)*4.4}" height="20" fill="{color}"/><path d="M{365+lo*4.4} {y-6}v12m0-6h{(hi-lo)*4.4}m0-6v12" stroke="#081e25" stroke-width="2"/><text x="595" y="{y+5}" text-anchor="end">{v:+.1f}</text>')
for tick in [-30,0,30]:
    svg.append(f'<text x="{365+4.4*tick}" y="239" text-anchor="middle">{tick:+d}</text>')
svg.append('</g></g></svg>')

records={}
for d in DOMAINS:
    records[d]={}
    for s in SEEDS:
        r=load(s,d)
        t=r['probes'][:,2:4]
        k=np.searchsorted(r['at'],t)
        assert (r['at'][k]==t).all()
        e=((r['scored']-r['y'][:,t-CUT,None])**2).mean(-1)
        choice=r['chosen'][:,k[:,1]]
        proposed=r['age'][0,k[:,0]]==1
        options=[('Repeat helped',np.where(choice[0],e[0,:,1,1]-e[0,:,1,0],-np.inf).argmax()),
                 ('Sustained fault hurt',(e[2,:,0,0]-e[2,:,0,1]).argmax())]
        if (~proposed).any():
            options.append(('No proposal',np.where(~proposed,e[0,:,1,0],-np.inf).argmax()))
        for n in np.flatnonzero(choice[2]):
            options.append(('False correction',n))
        items=[]
        for name,i in options:
            l,m,f,g,h=r['probes'][i]-CUT
            items.append(dict(label=name,probe=int(i+1),ticks=[int(v) for v in (l,m,f,g,h)],
                y=r['y'][:,l:h].tolist(),b=r['b'][:,[f,g]].tolist(),x=r['x'][[f,g]].tolist(),
                code=r['z'][[f,g]].tolist(),pred=r['scored'][:,i].tolist(),
                down=r['down'][:,k[i]].tolist(),age=r['age'][:,k[i]].tolist(),
                chosen=r['chosen'][:,k[i]].tolist()))
        records[d][s]=items
render(BASE,''.join(svg),dict(names=names,cases=cases,records=records),main=main,split=by_case('cases'),
       overall=by_case('all'),effects=effects,step=step,defer=defer)
