import json
import numpy as np
from run import load,BASE,SEEDS,CASES,WINDOW,METHODS
from score import NAMES,masks
from reports.notebook import table,render,bars

report=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
decision=report['decision']
assert all(decision['gates'].values()) and decision['gain']
result=report['scores']['Ordered']
teal,rust,gray='#006e6a','#b84425','#415e6b'
def pct(v):return f'{v:.2%}'
def ci(v):return f'{pct(v[0])} [{100*v[1]:.2f}, {100*v[2]:.2f}]'


def plot():
    svg=['''<svg xmlns="http://www.w3.org/2000/svg" width="540" height="312" viewBox="0 0 540 312" role="img">
<title>On clear pairs the reading helps with the observed signal and history helps with the hidden one.</title>
<rect width="540" height="312" rx="8" fill="#eef3ef"/><g font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#122e38">
<text x="17" y="31" font-size="20" font-weight="bold">Which predictions survive a reversal?</text>
<text x="17" y="61">Error saved across both versions of the same tick</text>''']
    for k in [-50,0,50,100]:
        x=244+2.26*k
        ink='#526468' if k==0 else '#c3d1cd'
        svg.append(f'<path d="M{x} 76V255" stroke="{ink}"/><text x="{x}" y="280" text-anchor="middle">{k}%</text>')
    for j,(k,g) in enumerate([('affected','Measured'),('hidden','Hidden')]):
        for i,(m,color) in enumerate([(1,gray),(2,rust),(0,teal)]):
            v=result['Clear '+k]['ci'][m][0]
            y=82+j*95+i*24
            if i==1:svg.append(f'<text x="14" y="{y+12}" font-weight="bold">{g}</text>')
            x=244+226*v
            svg.append(f'<rect x="{min(244,x)}" y="{y}" width="{abs(226*v)}" height="15" fill="{color}"/><text x="{max(244,x)+6}" y="{y+13}" text-anchor="start">{v:.1%}</text>')
    for x,m,c in [(65,1,gray),(222,2,rust),(375,0,teal)]:
        svg.append(f'<rect x="{x}" y="293" width="24" height="10" fill="{c}"/><text x="{x+31}" y="304">{METHODS[m]}</text>')
    return ''.join(svg)+'</g></svg>'


def samples(a,row):
    sl=WINDOW
    clear,same=masks(a)
    p=np.stack([a['pred'][sl,0],a['tp']],1).astype(float)
    y=np.stack([a['y'][sl,:4],a['twin'][:,:4]],1)
    spill=(((p[:,0,0]-p[:,1,0])**2)*(~same)).sum(-1)
    loss=((p[:,:,0]-y)**2-(p[:,:,10]-y)**2).sum((1,2))
    # Compare the retrospective fit for the natural window, held fixed in both views.
    best=p[:,:,10]+np.einsum('tbmk,m->tbk',p[:,:,1:3]-p[:,:,10,None],row['Absent A']['coef'])
    p=np.concatenate([p,best[:,:,None]],axis=2)
    take=[np.where(clear)[0][0],np.argmax(np.where(clear,spill,-1)),np.argmax(loss)]
    take+=np.linspace(0,len(clear)-1,13,dtype=int).tolist()
    out=[]
    for k in take:
        t=sl.start+int(k)
        j=int(a['pick'][t])+4
        out.append(dict(t=t,same=same[k].tolist(),clear=bool(clear[k]),b=j-3,reading=[a['y'][t,j],a['twin'][k,j]],
                x=a['x'][t,:4].tolist(),bx=a['x'][t,j].tolist(),y=y[k].tolist(),p=p[k].tolist(),
                gain=float(a['weights'][t,0]),prior=a['codes'][t,2].tolist(),raw=a['p'][t].tolist()))
    return out


def tables():
    stats,tests,per,detail=[],[],[],[]
    for case,scores in report['scores'].items():
        for k,r in scores.items():
            for j,name in enumerate(NAMES):
                stats.append([case,k,name,r['count'],f"{r['mse'][j]:.5f}",ci(r['ci'][j]),pct(r['pooled'][j]),
                              r['wins'][j],pct(r['harm'][j])])
        for k,v in diag[case].items():detail.append([case,k,*map(pct,v)])
    for k,v in decision['contrasts'].items():tests.append([k,ci(v)])
    for s,o,b in zip(SEEDS,report['rows']['Ordered'],report['rows']['Scrambled']):
        a=o['Absent A']['saved']
        m=b['Lifetime Active']['saved']
        per.append([s,o['clear'],pct(a[0]-a[-1]),pct(o['First block A']['saved'][0]),
                   pct(min(o['Final '+g]['saved'][8] for g in 'AC')),
                   pct(o['Clear affected']['saved'][0]),pct(o['Clear hidden']['saved'][0]),
                   pct(o['spill']),pct(m[0]-m[1]),'Miss' if decision['failed'][str(s)] else 'Pass'])
    return dict(stats=table(['Stream','Window','Rule','Queries','MSE','Saved [95%]','Pooled','Wins /20','Harm'],stats),
        tests=table(['Contrast','Difference [95%]'],tests),
        per=table(['Seed','Clear pairs','vs Best','Return block','Old min','Affected','Hidden','Spill','Shuffled gap','Joint'],per),
        detail=table(['Stream','Active window','Gain','Measured · Center','Current','Hidden · Center','Current'],detail))

records={c:{s:samples(load(s,c),row) for s,row in zip(SEEDS,report['rows'][c])} for c in CASES}
bars2=bars('What helps an absent reader?',[(NAMES[i],result['Absent A']['ci'][i][0],teal if i==0 else rust if i==11 else gray)
                                                for i in [1,2,4,5,11,0]],percent=True)
render(BASE,plot(),dict(names=NAMES,records=records),comparison=bars2,**tables())
