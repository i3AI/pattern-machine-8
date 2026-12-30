import json
import numpy as np
from reports.notebook import render,table
from run import BASE,B,N,CASES,SEEDS,ORDERS,METHODS,load,input_rows
from score import U,errors

res=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
teal,rust,gray='#006e6a','#b84425','#415e6b'
def pct(v):return 'Undefined' if v is None else f'{v:.2%}'
def ci(v):return f'{pct(v[0])} [{100*v[1]:.2f}, {100*v[2]:.2f}]' if v[0]!=None else 'Undefined'


def chart(ordered=True):
    title='Forecasting from raw readings' if ordered else 'How much survives shuffling?'
    names=CASES if ordered else ORDERS
    svg=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="540" height="343" viewBox="0 0 540 343" role="img">
<title>{title}</title><rect width="540" height="343" rx="8" fill="#eef3ef"/>
<g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="16">
<text x="16" y="31" font-size="21" font-weight="bold">{title}</text>
<text x="16" y="59">Mean squared error saved against Local</text>''']
    for j in range(4):
        x=130+98*j
        svg.append(f'<path d="M{x} 75V271" stroke="#bdcfc9"/><text x="{x}" y="292" text-anchor="middle">{j*(20 if ordered else 5)}%</text>')
    labels=['Prior','Direct','Long','Wide'] if ordered else ['Springs','Traffic']
    for j,label in enumerate(labels):
        y=100+j*48 if ordered else 124+j*91
        svg.append(f'<text x="16" y="{y+4}">{label}</text>')
        for i,(name,col) in enumerate(zip(names,[teal,rust])):
            c,order,m=(name,'Ordered',METHODS.index(label)) if ordered else (label,name,0)
            v,lo,hi=res[c]['scores'][order][U]['ci'][m]
            scale=490 if ordered else 1960
            center=y+(-1 if not i else 1)*(10 if ordered else 17)
            h=7 if ordered else 11
            x=130+scale*min(v,0)
            a,b=130+scale*lo,130+scale*hi
            svg.append(f'<rect x="{x}" y="{center-h}" width="{abs(scale*v)}" height="{2*h}" fill="{col}"/><path d="M{a} {center}H{b}M{a} {center-4}v8M{b} {center-4}v8" stroke="#122e38" stroke-width="1.6"/><text x="{max(130,b)+10}" y="{center+5}" font-size="14">{v:.2%}</text>')
    for x,c,col in [(100,names[0],teal),(300,names[1],rust)]:
        svg.append(f'<rect x="{x}" y="314" width="25" height="12" fill="{col}"/><text x="{x+36}" y="326">{c}</text>')
    return ''.join(svg)+'</g></svg>'


def examples(a,k,y):
    loss=errors(a,k,y)['Unrevealed']
    gap=loss[:,0]-loss[:,3]
    row=np.arange(N)
    seen=(row[:,None]+1)*((np.arange(12)==a['ref'][:,None])|(np.arange(12)==a['end'][:,None]))
    last=np.maximum.accumulate(np.vstack([np.zeros(12,dtype=int),seen[:-1]]),0)-1
    out=[]
    for t in [2*B,B-1,B,2*B-1,3*B,N-1,gap.argmax(),gap.argmin()]:
        t=int(t)
        start=t-t%4
        sl=slice(start,start+4)
        ix=last[sl]
        physical=np.arange(N)[sl] if k==0 else a['order'][sl]
        road=None if 'cells' not in a else np.unpackbits(a['cells'][physical],axis=1).tolist()
        site=None if road is None else ((int(a['site'])+24*((physical>=B)&(physical<3*B)))%48).tolist()
        hist=np.arange(start-16,start)
        b=a['ref'][hist]
        out.append(dict(t=start,focus=t-start,ref=a['ref'][sl].tolist(),end=a['end'][sl].tolist(),
                y=y[sl].tolist(),prev=np.where(ix>=0,y[ix,np.arange(12)],0).tolist(),when=ix.tolist(),
                p=a['pred'][k,sl].tolist(),perm=a['perm'].tolist(),road=road,site=site,source=physical.tolist(),
                history=np.where(hist>=0,y[hist,b],0).tolist(),ids=np.where(hist>=0,b,-1).tolist()))
    return out


def tables():
    stats,gaps,checks,bins,tests=[],[],[],[],[]
    for c,r in res.items():
        d=r['decision']
        assert d['prior'] and d['current'] and d['revised']
        for k in ['prior','current','revised']:tests.append([c,k.title(),', '.join(d[k]) or 'None'])
        for order,values in r['scores'].items():
            for key,v in values.items():
                for j,m in enumerate(METHODS):
                    stats.append([c,order,key,m,f"{v['mse'][j]:.5f}",ci(v['ci'][j]),pct(v['pooled'][j]),v['wins'][j],pct(v['harm'][j])])
            for window,key in [('Whole','whole'),('Two changes','changes'),('Remainder','other')]:
                for j in [0,1,6,7,8]:
                    bins.append([c,order,window,METHODS[j],*[pct(v) for v in diag[c][order][key][j]]])
        for name,v in d['gaps'].items():gaps.append([c,name,ci(v)])
        for s,a in zip(SEEDS,r['rows']['Ordered']):
            checks.append([c,s,*[pct(a[key]['saved'][j]) for key,j in [(U,0),('Absent A',0),('First block A',0),('Final A',2),('Final C',2)]],
                           ', '.join(d['failed'][str(s)]) or 'Pass'])
    return dict(stats=table(['Domain','Order','Window','Rule','MSE','Saved [95%]','Pooled','Wins','Harm'],stats),
             contrasts=table(['Domain','Ordered comparison','Difference [95%]'],gaps),
             checks=table(['Domain','Seed','Lifetime','Absent A','Return block','Old A','Old C','Misses'],checks),
             tests=table(['Domain','Path','Missed checks'],tests),bins=table(['Domain','Order','Window','Method','Total','Mean','Fluctuations'],bins))


records={}
for c in CASES:
    records[c]={o:{} for o in ORDERS}
    for s in SEEDS:
        a=load(s,c)
        for k,y in enumerate(input_rows([a])):records[c][ORDERS[k]][s]=examples(a,k,y)
render(BASE,chart(),dict(names=METHODS,records=records),shuffle=chart(False),**tables())
