"""Turn the complete paired records into an offline visual comparison."""
import json
import numpy as np
from reports.notebook import render,table
from run import BASE,SEEDS,DOMAINS,SPEEDS,TRAIN,SETS
from score import load,queries

names=['Error memory','Raw memory','Difference','Fixed clock','Late message','Projection','First listener','Copy','Local']
labels=['Pitch · fast','Pitch · slow','Motion · fast','Motion · slow']
keys=[(d,v) for d in DOMAINS for v in SPEEDS]
result=json.loads((BASE/'summary.json').read_text())['results']
diagnostic=json.loads((BASE/'diagnostic.json').read_text())
stats=[result[d][v] for d,v in keys]
extra=[diagnostic[d][v] for d,v in keys]
assert all(a['passed'] for a in stats)


def interval(a):
    mid,low,high=np.array(a)*100
    return f'{mid:+.2f} ({low:+.2f}, {high:+.2f})'


def row(label,key,i=0):
    return [label,*[f"{a['mean'][key][i]:.2%}" for a in stats]]


def grid(rows):
    return table(['Measure',*labels],rows)


primary=grid([row(n,'held',i) for i,n in enumerate(names)]+[
    ['Local MSE',*[f"{a['mean']['held_mse'][-1]:.3f}" for a in stats]]])
comparisons=grid([['Minus '+names[i],*[interval(a['gaps'][k]) for a in stats]]
                  for i,k in enumerate(stats[0]['gaps'],1)])
geometry=grid([row('Error · same pattern','held_match'),row('Raw · same pattern','held_match',1),
               row('Difference · same pattern','held_match',2),row('Fixed · same pattern','held_match',3)]+
              [row(n+' · direction','held_direction',i) for i,n in enumerate(names)])
transfer=grid([row(label,k) for label,k in [('Seen offsets','seen'),('Withheld pairs','held'),
                ('Novel offsets','novel'),('All transitions','all'),('Training · blocks 3–4','early'),
                ('Training · blocks 8–9','late')]]+
              [row('First listener · all','all',6),row('First listener · novel','novel',6),
               ['Arrivals per tick',*[f"{a['mean']['rate']:.2%}" for a in stats]],
               *[[n,*[round(a['mean'][k]*20) for a in stats]] for k,n in
                 [('count','Detected arrivals'),('miss','Timing mismatches / 2,880'),
                  ('identical','Identical local pairs / 480'),('worse','Worse than Local / 960')]]])
crossed=grid([[n,*[f"{a['held'][j]:.2%}" for a in extra]] for j,n in
               enumerate(['Error → error','Error → difference','Difference → error','Difference → difference'])]+
             [['Error minus full Difference',*[interval(a['vs_delta']) for a in extra]]])
svg=['''<svg xmlns="http://www.w3.org/2000/svg" width="610" height="271" viewBox="0 0 610 271" role="img">
<title>Prediction error saved on unfamiliar combinations of pattern and offset</title>
<rect width="610" height="271" rx="7" fill="#f0f5f2"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38"><text x="16" y="28" font-size="18" font-weight="bold">Error saved on withheld combinations</text>
<g font-size="15"><rect x="17" y="43" width="17" height="13" fill="#006e6a"/><text x="43" y="55">Updating listener</text>
<circle cx="212" cy="50" r="5" fill="#ffc198" stroke="#583520"/><text x="227" y="55">First listener</text></g>''']
for j,r in enumerate(stats):
    y=83+41*j
    a=r['mean']['held']
    _,lo,hi=r['gaps']['local']
    svg.append(f'<text x="16" y="{y+6}" font-size="16">{labels[j]}</text><rect x="151" y="{y-11}" width="370" height="22" fill="#dae5e1"/><rect x="151" y="{y-11}" width="{a[0]*370}" height="22" fill="#006e6a"/><path d="M{151+370*lo} {y-6}v12m0-6h{370*(hi-lo)}m0-6v12" stroke="#081e25" stroke-width="2"/><circle cx="{151+a[6]*370}" cy="{y}" r="6" fill="#ffc198" stroke="#583520"/><text x="591" y="{y+6}" font-size="16" text-anchor="end">{a[0]:.1%}</text>')
for v in range(5):
    x=151+92.5*v
    svg.append(f'<text x="{x}" y="250" font-size="15" text-anchor="middle">{v*25}%</text>')
svg.append('</g></svg>')

records={}
for d,v in keys:
    records[d+v]={}
    for s in SEEDS:
        a=load(s,d,v)
        rows,i,y,match=queries(a)
        idx={tuple(row):j for j,row in enumerate(rows.tolist())}
        p=a['pred'][i]
        mse=((p-y[:,None])**2).mean(2)
        origins=a['starts'][(np.arange(TRAIN,len(a['rows']))*8)[:,None]+np.arange(8)]
        def one(j):
            m,off,group,rep=rows[j]
            return dict(pattern=int(m),offset=a['offsets'][off].tolist(),sample=int(j),
                        x=a['x'][origins[j,:6]+1].tolist(),y=y[j].tolist(),pred=p[j].tolist(),
                        duration=np.diff(origins[j]).tolist(),matches=match[j].sum(1).tolist(),
                        readings=a['x'][a['times'][i[j]-np.arange(5,-1,-1)]].tolist(),
                        time=int(a['times'][i[j]]-a['cut']),start=int(origins[j,6]-a['cut']))
        selected=[]
        for g in range(3):
            eligible=np.flatnonzero(rows[:,2]==g)
            gain=mse[:,-1]-mse[:,0]
            for j in (eligible[0],eligible[gain[eligible].argmax()],eligible[gain[eligible].argmin()]):
                m,off,group,rep=rows[j]
                selected.append([one(j),one(idx[m^1,off,group,rep])])
        records[d+v][s]=selected
render(BASE,''.join(svg),dict(names=names,records=records),primary=primary,comparisons=comparisons,
       geometry=geometry,transfer=transfer,crossed=crossed)
