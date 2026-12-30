"""Static tables and paired branch inspector from 028 records."""
import json
import numpy as np
from reports.notebook import render,table
from score import BASE,LABELS,METHODS,SEEDS,K,N,CELLS,load
from diagnose import file
data=json.loads((BASE/'summary.json').read_text())
main=data['results']
diag=json.loads((BASE/'diagnostic.json').read_text())
names=METHODS+['Select alone*','Expert alone*']
pct=lambda v:'—' if v is None else f'{v:.1%}'


def interval(row):
    v,l,u=row
    return f'{100*v:+.1f} [{100*l:+.1f}, {100*u:+.1f}]'


def chart(conflict):
    key='conflict' if conflict else 'aligned'
    title='Conflicting query meanings' if conflict else 'Compatible query meanings'
    out=[f'''<svg role="img" xmlns="http://www.w3.org/2000/svg" width="552" height="365" viewBox="0 0 552 365">
<title>{title}. Error saved on the weaker rule.</title><rect width="552" height="365" rx="7" fill="#eef3ef"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#122e38" font-size="16"><text x="17" y="30" font-size="21" font-weight="bold">{title}</text>''']
    colors=['#006e6a','#ae4727','#647e91']
    for i,v in enumerate(['Select','Whole','Expert']):
        out.append(f'<rect x="{17+105*i}" y="47" width="14" height="14" fill="{colors[i]}"/><text x="{39+105*i}" y="60">{v}</text>')
    for v in [-30,0,30,60,90]:
        x=221+v*2.64
        out.append(f'<path d="M{x} 77V328" stroke="{"#415e6b" if v==0 else "#c7d4cf"}"/><text x="{x}" y="350" text-anchor="middle">{v}%</text>')
    for i,cond in enumerate(k for k in main if key in k):
        d,_,o=cond.split()
        y=83+62*i
        out.append(f'<text x="17" y="{y+29}">{"Tones" if d=="tone" else "Paths"} · {o}</text>')
        for j,k in enumerate([0,1,5]):
            v=main[cond]['mean']['saved'][4][k]
            out.append(f'<rect x="{221+min(264*v,0)}" y="{y+j*17}" width="{abs(264*v)}" height="13" fill="{colors[j]}"/><text x="535" y="{y+12+j*17}" text-anchor="end">{pct(v)}</text>')
    return ''.join(out)+'</g></svg>'


def probes(s,cell):
    a=load(s,*cell)
    x=a['x']
    ends=a['durations'].cumsum()
    with np.load(file(s,*cell)) as z:
        extra=z['pred'][:,:16,[1,3]].reshape(32,2,x.shape[1])
    for h in range(32):
        i=2*N+h
        start,end=a['starts'][i],a['stop'][i]
        times=ends[(ends>start)&(ends<=end)]-1
        assert times[-1]==end-1
        q=a['query'][i]
        log=a['state'][i]
        # Keep the exact decision bit even where displayed floats are rounded.
        yield dict(pair=a['pairs'][i].tolist(),x=x[times].tolist(),ticks=(times-start).tolist(),
                   target=x[end].tolist(),pred=(x[end-1]+np.vstack((a['forecast'][i],extra[h]))).tolist(),
                   gain=a['probe_gain'][h].tolist(),slot=int(log[0]),match=bool(log[1]),
                   odds=log[5].item(),route=int(log[7]),split=bool(log[6]),gate=log[8:13].tolist(),
                   alarm=int(log[2]),enabled=int(log[13]),visits=int(log[14]),step=int(q-a['bounds'][h]+a['bounds'][0]))


primary,stats,raw,extra,cost,decision=[],[],[],[],[],[]
records={}
for cell in CELLS:
    key=' '.join(cell)
    r=main[key]
    m=r['mean']
    q=diag[key]
    records[key]={s:list(probes(s,cell)) for s in SEEDS}
    for j,name in enumerate(METHODS):
        primary.append([key,name]+[pct(row[j]) for row in m['saved']])
    for k,v in r['gains'].items():
        stats.append([key,k,interval(v)])
    for j in [0,1,2,3,5,6,7]:
        raw.append([key,LABELS[j],int(sum(row[0] for row in r['rows']['cost'])) if j==7 else (3840 if j<2 else 320),
                    *[f"{m['loss'][j][k]:.4f}" for k in (0,1,5,9)]])
    for j,label in enumerate(['New','Familiar','All pairs']):
        for h,rule in enumerate(['First','Second','Joint']):
            values=q['joint'][j] if h==2 else q['mean'][j][h]
            bounds='—' if h==2 else interval([q['delta'][j][h][0],q['ci'][0][j][h][0],q['ci'][1][j][h][0]])
            extra.append([key,label,rule,*map(pct,values[:5]),bounds])
    ch=m['cost']
    decision.append([key,20-len(r['failed']),interval(r['bounds'][0]),pct(ch[10]),pct(ch[11]),
                     ', '.join(k for k,v in r['gates'].items() if not v) or 'Pass'])
    cost.append([key]+[f'{v:,.1f}' for v in ch[:5]+ch[7:10]]+[pct(ch[14]),f'{ch[15]:.1f}'])
render(BASE,chart(True),dict(names=names,records=records),aligned=chart(False),
       primary=table(['Condition','Predictor',*LABELS],primary),
       raw=table(['Condition','Window','Forecasts','Select MSE','Whole MSE','Expert MSE','Copy MSE'],raw),
       stats=table(['Condition','Select minus','Points [95%]'],stats),
       decisions=table(['Condition','Wins','Joint % [95%]','Split use','Recognition','Failed criteria'],decision),
       explore=table(['Condition','Examples','Rule','Select','Alone*','Expert','Alone*','Local','Change for Select [95%]'],extra),
       cost=table(['Condition','Ticks','Arrivals','Due','Keys','Rows','Delay','Enabled','Replays','Use','Peak'],cost))
