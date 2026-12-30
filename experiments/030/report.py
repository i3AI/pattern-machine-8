"""Offline evidence, with selectable measured windows from every stream."""
import json
import numpy as np
from reports.notebook import render,table
from run import BASE,B,N,WORLDS,SEEDS,METHODS,load
from diagnose import EXTRA,PAIRS,file

main=json.loads((BASE/'summary.json').read_text())
extra=json.loads((BASE/'diagnostic.json').read_text())
labels=['Waves','Reservoir','Noise']
colors=['#b84425','#006e6a','#415e6b']
pct=lambda v:f'{v:.2%}'
def ci(v):
    return f'{v[0]*100:+.2f} [{100*v[1]:+.2f}, {100*v[2]:+.2f}]'


def plot():
    out=['''<svg xmlns="http://www.w3.org/2000/svg" width="580" height="362" viewBox="0 0 580 362" role="img">
<title>Mean savings in squared error against Local over all ticks</title><rect width="580" height="362" rx="8" fill="#eef3ef"/>
<g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="17"><text x="18" y="30" font-size="20" font-weight="bold">Error saved over the full stream</text>''']
    for j,v in enumerate(['Error','Reading','Flat']):
        x=18+133*j
        out.append(f'<rect x="{x}" y="49" width="15" height="15" fill="{colors[j]}"/><text x="{x+24}" y="63">{v}</text>')
    for tick in (-10,0,10,20,30,40,50):
        x=184+tick*6
        out.append(f'<path d="M{x} 80V320" stroke="{"#415e6b" if tick==0 else "#c7d4cf"}"/><text x="{x}" y="346" text-anchor="middle">{tick}%</text>')
    for i,w in enumerate(WORLDS):
        block=main[w]['windows']['All']
        y=91+80*i
        out.append(f'<text x="14" y="{y+33}">{labels[i]}</text>')
        for j,k in enumerate([1,2,5]):
            v,l,h=block['bounds'][k]
            t=y+20*j
            out.append(f'<rect x="{184+min(0,v)*600}" y="{t}" width="{abs(v)*600}" height="14" fill="{colors[j]}"/><path d="M{184+600*l} {t+7}H{184+600*h} M{184+600*l} {t+3}v8 M{184+600*h} {t+3}v8" stroke="#122e38" stroke-width="1.5"/><text text-anchor="end" x="563" y="{t+13}">{v:.1%}</text>')
    return ''.join(out)+'</g></svg>'


def trace():
    # Compute the transition curve from squared losses, with bins aligned on the return.
    out=['''<svg xmlns="http://www.w3.org/2000/svg" width="580" height="362" viewBox="0 0 580 362" role="img"><title>Wave forecast error near return to the initial speed</title><rect width="580" height="362" rx="8" fill="#eef3ef"/>
<g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="17"><text x="18" y="30" font-size="20" font-weight="bold">Waves when the original speed returns</text>''']
    vals=[]
    for s in SEEDS:
        a=load(s,'Waves')
        w=slice(2*B-128,2*B+512)
        loss=(a['pred'][w]-a['x'][1:][w,None])**2
        vals.append(loss.reshape(20,32,-1).mean(1))
    m=np.mean(vals,0)
    top=np.ceil(m[:,[0,1,2,5]].max()*20)/20
    X=lambda i:74+i*24
    Y=lambda v:294-198*v/top
    for v in np.linspace(0,top,5):
        out.append(f'<path d="M74 {Y(v)}H554" stroke="#c7d4cf"/><text text-anchor="end" x="67" y="{Y(v)+5}">{v:.3f}</text>')
    for i in [0,4,8,12,16,20]:
        out.append(f'<text text-anchor="middle" x="{X(i)}" y="316">{32*(i-4)}</text>')
    out.append(f'<path d="M{X(4)} 80V294" stroke="#122e38" stroke-dasharray="4 4"/><text x="295" text-anchor="middle" y="346">Ticks from return</text>')
    for j,k in enumerate([1,2,5,0]):
        c=(colors+['#76528a'])[j]
        x=18+133*j
        out.append(f'<rect x="{x}" y="49" width="15" height="15" fill="{c}"/><text x="{x+24}" y="63">{METHODS[k]}</text>')
        points=' '.join(f'{X(i+.5)},{Y(v)}' for i,v in enumerate(m[:,k]))
        out.append(f'<polyline points="{points}" stroke="{c}" stroke-width="3" fill="none"/>')
    return ''.join(out)+'</g></svg>'


def sample(seed,w):
    a=load(seed,w)
    with np.load(file(seed,w)) as f:
        p=np.column_stack([a['pred'],f['pred'][:,1:]])
    records={}
    for label,t in [('Return',2*B),('Speed up',B),('Final',N-128)]:
        sl=slice(t,t+128)
        records[label]=dict(t=t,x=a['x'][t-31:t+129].tolist(),p=p[sl].tolist(),
                            release=a['release'][sl].tolist(),prior=a['pred'][t-32:t,0].tolist())
        # Audit the data consumed by the interactive charts before rounding.
        same=records[label]
        np.testing.assert_array_equal(np.array(same['x'])[32:],a['x'][1:][sl])
        np.testing.assert_array_equal(same['p'],p[sl])
    return records


records={}
metrics,criteria,contrasts,follow,attrib,windows=[],[],[],[],[],[]
for w,label in zip(WORLDS,labels):
    records[label]={seed:sample(seed,w) for seed in SEEDS}
    r=main[w]
    for m,g in r['verdict'].items():
        criteria.append([label,m,20-len(g['failed']),ci(r['windows']['All']['bounds'][METHODS.index(m)]),
                         ', '.join(k for k,test in g['gates'].items() if not test) or 'Pass'])
        for k,iv in g['diffs'].items():
            contrasts.append([label,m,k,ci(iv)])
    for k,block in r['windows'].items():
        windows.append([label,k,block['n']]+[pct(block['saved'][j]) for j in [1,2,5,6,7]])
        for j,m in enumerate(METHODS):
            metrics.append([label,k,m,f"{block['mse'][j]:.5f}",ci(block['bounds'][j]),pct(block['copy'][j])])
        e=extra[w]['windows'][k]
        follow.append([label,k]+[pct(v) for v in e['mean']])
    for (j,i),diff in zip(PAIRS,extra[w]['windows']['All']['diffs']):
        attrib.append([label,EXTRA[j]+' minus '+EXTRA[i],ci(diff)])
render(BASE,plot(),dict(records=records,names=METHODS+[v+'*' for v in EXTRA[1:]]),trace=trace(),
       metrics=table(['Stream','Window','Model','MSE','Saved vs Local · % [95%]','vs Copy'],metrics),
       criteria=table(['Stream','Model','Wins / 20','All ticks · % [95%]','Failed checks'],criteria),
       windows=table(['Stream','Window','Targets','Error','Reading','Flat','Old error','Old reading'],windows),
       contrasts=table(['Stream','Model','Minus','Points [95%]'],contrasts),
       follow=table(['Stream','Window',*EXTRA],follow),
       attrib=table(['Stream','Comparison','Points [95%]'],attrib))
