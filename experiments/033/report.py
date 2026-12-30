"""Produce the offline plots, tables, and paired counterfactual inspector."""
import json
import numpy as np
from reports.notebook import render,table
from run import BASE,N,METHODS,WORLDS,SEEDS,DIRS,SRC,DST,load,probes

R=json.loads((BASE/'summary.json').read_text())
D=json.loads((BASE/'diagnostic.json').read_text())
def ci(v):
    return f'{v[0]:.2%} [{100*v[1]:.2f}, {100*v[2]:.2f}]'


def chart(fault=False):
    title='Cost of misleading evidence' if fault else 'First predictions after a change'
    o=[f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="312" viewBox="0 0 520 312" role="img">
<title>{title}</title><rect width="520" height="312" rx="8" fill="#eef3ef"/><g fill="#122e38" font-family="Helvetica,Arial,sans-serif" font-size="16">
<text x="18" y="30" font-size="21" font-weight="bold">{title}</text>
<text x="18" y="56" fill="#51666a">{"Error divided by local error · lower is better" if fault else "Error saved relative to Local · higher is better"}</text>''']
    rows=[('All','Clean'),('One','One inverted'),('Four','All inverted'),('Separate','Separate')] if fault else [(0,'Shared'),(1,'Old reader'),(5,'Relay'),(7,'Known')]
    for i in range(5):
        x=134+69*i
        ink='#51666a' if fault and i==1 else '#ced6d1'
        o.append(f'<path d="M{x} 75V270" stroke="{ink}"/><text x="{x}" y="294" text-anchor="middle">{str(i)+"×" if fault else str(i*25)+"%"}</text>')
    for i,(k,name) in enumerate(rows):
        y=89+48*i
        if fault:
            v,h,l=1-np.array(R['Separate' if k=='Separate' else 'Common']['All' if k=='Separate' else k]['ci'][0])
            scale=69
            label=f'{v:.3f}×'
        else:
            v,l,h=R['Common']['Switch']['ci'][k]
            scale=276
            label=f'{v:.1%}'
        color=('#b84425' if v>1 else '#006e6a') if fault else ['#006e6a','#378d82','#915b45','#415e6b'][i]
        o.append(f'<text x="17" y="{y+15}">{name}</text><rect x="134" y="{y}" height="19" width="{v*scale}" fill="{color}"/><path d="M{134+l*scale} {y+10}H{134+h*scale} M{134+l*scale} {y+4}v12 M{134+h*scale} {y+4}v12" stroke="#122e38" stroke-width="1.8"/><text x="500" y="{y+15}" text-anchor="end">{label}</text>')
    return ''.join(o)+'</g></svg>'


def samples(a):
    pred=probes(a)[1]
    code=probes(a,'codes')[1]
    change=a['sign'][-4096:,0]!=a['sign'][-4097:-1,0]
    result=[]
    for d in [4,5]:
        A,B=SRC[d]*4,DST[d]*4
        src=slice(A,A+4)
        dst=slice(B,B+4)
        mask=np.where(change)[0]
        ix=list(mask[np.linspace(0,len(mask)-1,12).astype(int)])
        target=a['y'][-4096:,dst]
        for j in [d,d+2,d+4]:
            loss=((pred[:,j,[0,8]]-target[:,None])**2).mean(2)
            ix.append((loss[:,0]-loss[:,1]).argmax())
        records=[]
        for i in ix:
            t=8192+i
            records.append(dict(t=int(t),change=bool(change[i]),x=a['x'][t,src].tolist(),z=a['x'][t,dst].tolist(),
                y=a['y'][t,src].tolist(),inv=a['inverted'][t,src].tolist(),target=target[i].tolist(),
                code=code[i,d::2,0].tolist(),pred=pred[i,d::2].tolist()))
        result.append(records)
    return result


names=dict(Before=DIRS[:2],Training=['Active'],Neighbors=DIRS[:4])
main,values,tests,diag=[],[],[],[]
for name,r in R.items():
    for k in r['rows'][0]:
        s=r[k]
        main.append([name,k,s['n'],ci(s['ci'][0]),ci(s['ci'][5]),ci(s['ci'][6])])
        for j,m in enumerate(METHODS):
            for i,d in enumerate(names.get(k,DIRS[4:])):
                values.append([name,k,d,m,f"{s['mse'][i][j]:.5f}",f"{s['saved'][i][j]:.2%}",ci(s['ci'][j])])
    for k,v in r['contrasts'].items():
        tests.append([name,k,ci(v)])
    for t in [4,8,12]:
        for i,g in enumerate('ABC'):
            a=D[name]
            diag.append([name,t*1024,g,f"{a['norm'][t][i]:.3f}",f"{a['alignment'][t][i]:.4f}",f"{a['clip'][t][i]:.1%}"])
assert all(all(r['gates'].values()) for r in R.values())
render(BASE,chart(),dict(names=METHODS,records={w:{s:samples(load(s,w)) for s in SEEDS} for w in WORLDS}),
       faults=chart(True),
       main=table(['World','Window','Ticks','Shared [95%]','Relay [95%]','Fast [95%]'],main),
       values=table(['World','Window','Path','Method','MSE','Saved','Weakest [95%]'],values),
       tests=table(['World','Paired difference','Estimate [95%]'],tests),
       diag=table(['World','Tick','Group','Norm','Abs. cosine','At clip'],diag))
