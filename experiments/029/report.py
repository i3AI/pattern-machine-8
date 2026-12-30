"""Render measured comparisons and every new pair with its input reversal."""
import json
import numpy as np
from reports.notebook import render,table
from score import BASE,LABELS,METHODS,ROLES,SEEDS,K,N,CELLS,load
from diagnose import file
data=json.loads((BASE/'summary.json').read_text())
main=data['results']
diag=json.loads((BASE/'diagnostic.json').read_text())
names=METHODS+['Refit*']
pct=lambda v:'—' if v is None else f'{v:.1%}'


def interval(row):
    v,l,u=row
    return f'{100*v:+.1f} [{100*l:+.1f}, {100*u:+.1f}]'


def chart(driven):
    key='driven' if driven else 'reference'
    title='With an independent input' if driven else 'Earlier task, no extra input'
    out=[f'''<svg role="img" xmlns="http://www.w3.org/2000/svg" width="552" height="365" viewBox="0 0 552 365">
<title>{title}. Savings on unseen combinations for the weaker rule.</title><rect width="552" height="365" rx="7" fill="#eef3ef"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="16"><text x="17" y="30" font-size="21" font-weight="bold">{title}</text>''']
    colors=['#ae4727','#006e6a','#607d91']
    for i,v in enumerate(['Blend','Residual','Refit*']):
        out.append(f'<rect x="{17+123*i}" y="47" width="14" height="14" fill="{colors[i]}"/><text x="{39+123*i}" y="60">{v}</text>')
    for v in [-20,0,30,60,90]:
        x=194+v*2.92
        out.append(f'<path d="M{x} 77V328" stroke="{"#415e6b" if v==0 else "#c7d4cf"}"/><text x="{x}" y="350" text-anchor="middle">{v}%</text>')
    for i,cond in enumerate(k for k in main if key in k):
        d,_,o=cond.split()
        y=83+62*i
        out.append(f'<text x="17" y="{y+29}">{"Tones" if d=="tone" else "Paths"} · {o}</text>')
        for j,v in enumerate(main[cond]['mean']['saved'][4][:2]+[diag[cond]['mean'][4]]):
            out.append(f'<rect x="{194+min(292*v,0)}" y="{y+j*17}" width="{292*abs(v)}" height="13" fill="{colors[j]}"/><text x="535" y="{y+12+j*17}" text-anchor="end">{pct(v)}</text>')
    return ''.join(out)+'</g></svg>'


def probes(s,cell):
    a=load(s,*cell)
    x=a['x']
    ends=a['durations'].cumsum()
    with np.load(file(s,*cell)) as z:
        fc=z['pred']
        w=z['coeff']
        pg=z['probe']
    idx=np.arange(2*N,len(a['stop'])).reshape(-1,2,64)
    # Add a familiar failure, matching the same pair across the two independently shuffled rounds.
    fam=idx[:,:,16:].ravel()
    error=((a['forecast'][fam,0]+x[a['stop'][fam]-1]-x[a['stop'][fam]])**2).mean(1)
    worst=a['pairs'][fam[error.argmax()]]
    for draws in idx:
        for rule in draws:
            j=rule[np.all(a['pairs'][rule]==worst,axis=1)][0]
            for i in [*rule[:16],j]:
                start,end=a['starts'][i],a['stop'][i]
                times=ends[(ends>start)&(ends<=end)]-1
                assert times[-1]==end-1
                log=a['state'][i]
                t=a['times'][a['query'][i]]
                yield dict(pair=a['pairs'][i].tolist(),x=x[times].tolist(),ticks=(times-start).tolist(),
                        target=x[end].tolist(),pred=(x[end-1]+np.vstack([a['forecast'][i],fc[i]])).tolist(),
                        gain=np.r_[a['probe_gain'][i-2*N],pg[i-2*N]].tolist(),f=a['drive'][t].tolist(),
                        observed=a['drive'][end-1].tolist(),role=ROLES[a['role'][i]],sign=int(a['sign'][i]),
                        l=log[10:10+x.shape[1]].tolist(),abc=log[4:7].tolist(),refit=w[i].tolist(),
                        hit=bool(log[1]),slot=int(log[0]),arrival=int(t-start))


primary,stats,raw,extra,cost,decision,effects=[],[],[],[],[],[],[]
records={}
for cell in CELLS:
    key=' '.join(cell)
    r=main[key]
    m=r['mean']
    q=diag[key]
    records[key]={s:list(probes(s,cell)) for s in SEEDS}
    for j,name in enumerate(names):
        values=[row[j] for row in m['saved']] if j<len(METHODS) else q['mean']
        primary.append([key,name]+[pct(v) for v in values])
        if cell[1]=='driven':
            eff=[row[j] for row in m['effect']] if j<len(METHODS) else q['effect']
            effects.append([key,name]+[pct(v) for v in eff])
    for k,v in r['gains'].items():
        stats.append([key,k,interval(v)])
    for j in [0,1,2,3,5,6,8,9,10]:
        raw.append([key,LABELS[j],int(sum(row[j] for row in r['rows']['counts'])),
                    *[f"{m['loss'][j][k]:.4f}" for k in (0,1,2,3,9)]])
    extra.append([key,pct(q['mean'][4]),pct(q['mean'][7]),pct(q['mean'][10]),
                  *[interval(v) for v in q['diffs'].values()]])
    ch=m['cost']
    decision.append([key,20-len(r['failed']),interval(r['bounds'][0]),pct(m['saved'][2][6]),
                     ', '.join(k for k,v in r['gates'].items() if not v) or 'Pass'])
    cost.append([key]+[f'{v:,.1f}' for v in ch[:7]]+[pct(ch[7])])
render(BASE,chart(False),dict(names=names,records=records),driven=chart(True),
       primary=table(['Condition','Predictor',*LABELS],primary),
       raw=table(['Condition','Window','Forecasts','Blend MSE','Residual MSE','Local MSE','Distant MSE','Copy MSE'],raw),
       stats=table(['Condition','Blend minus','Points [95%]'],stats),
       decisions=table(['Condition','Wins','Joint % [95%]','Old on first','Failed criteria'],decision),
       effects=table(['Condition','Model','Spurious','Input','Both'],effects),
       explore=table(['Condition','New','Known','All ticks','vs Blend','vs Residual','vs Drop mean'],extra),
       cost=table(['Condition','Ticks','Arrivals','Due','Keys','Rows','Alarm','Matches','On time'],cost))
