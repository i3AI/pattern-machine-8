"""Render cross-view comparisons on matched observations from the recorded runs."""
import json
import numpy as np
from run import BASE,SEEDS,WORLDS,GAINS,CELLS,N,METHODS,DIRS,WINDOWS,load
from score import LABELS
from diagnose import file,K
from reports.notebook import render,table

main=json.loads((BASE/'summary.json').read_text())
extra=json.loads((BASE/'diagnostic.json').read_text())
names=METHODS+['Rescale*','Via B*']
pct=lambda x:f'{x:.1%}'
def interval(row):
    return f'{100*row[0]:+.1f} [{100*row[1]:+.1f}, {100*row[2]:+.1f}]'


def chart(g):
    title='Full signal at B' if g=='ordinary' else 'Half signal at B'
    out=[f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 338" width="550" height="338" role="img">
<title>{title}. Squared error relative to the cut link. Lower is better.</title>
<rect width="550" height="338" rx="8" fill="#eef3ef"/>
<g font-family="Arial,Helvetica,sans-serif" font-size="16" fill="#122e38"><text x="17" y="30" font-size="21" font-weight="bold">{title}</text>
<text x="17" y="57">Error relative to Cut · lower is better</text>''']
    X=lambda p:255+60*np.log2(p)
    for tick in (.25,.5,1,2,4,8):
        x=X(tick)
        out.append(f'<path d="M{x} 75V298" stroke="{"#122e38" if tick==1 else "#ced8d4"}" stroke-width="{"1.6" if tick==1 else "1"}"/><text x="{x}" y="321" text-anchor="middle">{tick}×</text>')
    for i,w in enumerate(WORLDS):
        v=main[w+' '+g]['Final']
        y=91+i*116
        out.append(f'<text x="17" y="{y-3}" font-weight="bold">{"Reservoir" if i else "Waves"}</text>')
        for j,h in enumerate([0,4,3]):
            t=y+19+j*25
            gain,lo,hi=v['bounds'][h]
            x=X(1-gain)
            color=['#b84425','#006e6a','#51666a'][j]
            out.append(f'<text x="17" y="{t+5}" fill="{color}">{names[h]}</text><path d="M{X(1-hi)} {t}H{X(1-lo)}" stroke="{color}" stroke-width="3"/><circle cx="{x}" cy="{t}" r="6" fill="{color}"/><text x="529" y="{t+5}" text-anchor="end">{1-gain:.2f}×</text>')
    return ''.join(out)+'</g></svg>'


def examples(w,s):
    candidates=[]
    indices=list(range(0,K,256))
    for g in GAINS:
        a=load(s,w,g)
        x=a['x'][-K:].astype(float)*.3
        p=a['pred'][-K:,:2].astype(float)
        with np.load(file(s,w,g)) as d:
            ratio=d['ratio']
            p=np.concatenate([p,d['pred'][:,:2,1:]],axis=2)
        worst=((p[:,:,0]-x[:,[2,0]])**2).mean(2).argmax(0)
        indices.extend(worst.tolist())
        candidates.append((x,p,ratio,a['codes'][-K:]))
    np.testing.assert_array_equal(candidates[0][0][:,[0,2]],candidates[1][0][:,[0,2]])
    return [[dict(t=int(j)+N-K,x=x[j,[0,2]].tolist(),p=p[j].tolist(),ratio=float(ratio[j]),
                  code=(code[j,[0,2]]*.1).tolist()) for j in indices] for x,p,ratio,code in candidates]


gates,contrasts,windows,results,replays,train=[],[],[],[],[],[]
for k,r in main.items():
    label=k.replace('Store','Reservoir')
    v=r['Final']
    gates.append([label,20-len(r['failed']),interval(v['bounds'][0]),pct(v['saved'][7][0]),
                  pct(v['saved'][1][1]),pct(v['saved'][2][1]),interval(r['retention'])])
    for m,ci in r['contrast'].items():
        contrasts.append([label,m,interval(ci)])
    for j,m in enumerate(METHODS):
        train.append([label,m,f"{r['train']['train'][j]:.4f}",pct(r['train']['saved'][j])])
        for key in WINDOWS:
            val=r[key]
            if key=='Initial':
                if j==0:windows.append([label,key,m,'—','—',pct(val['saved'][2][j]),pct(val['saved'][3][j]),'—','—','—','—'])
                continue
            windows.append([label,key,m]+[pct(v[j]) for v in val['saved']])
        results.append([label,m,f"{v['mse'][0][j]:.4f}",f"{v['mse'][1][j]:.4f}",interval(v['bounds'][j])])
    e=extra[k]
    a=e['mean']
    for j,m in enumerate(['Shared','Rescale*','Via B*']):
        replays.append([label,m,pct(a[1+j]),pct(a[4+j]),f'{a[7+j]:.2f}×',pct(a[10+j]),
                        f'{a[0]:.3f}' if j==1 else '—',interval(e['contrasts'][j-1]) if j else '—'])

records={w:{s:examples(w,s) for s in SEEDS} for w in WORLDS}
render(BASE,chart('ordinary'),dict(records=records,names=names),weak=chart('weak'),
       gates=table(['Condition','Wins / 20','Endpoints % [95%]','Neighbors','Old C→A','Old B→A','Old B→A change · points'],gates),
       contrasts=table(['Condition','Shared minus','Points [95%]'],contrasts),
       windows=table(['Condition','Window','Model',*LABELS],windows),
       train=table(['Condition','Model','MSE','Saved'],train),
       results=table(['Condition','Model','A→C MSE','C→A MSE','Endpoints % [95%]'],results),
       replays=table(['Condition','Readout','Endpoints','Neighbors','RMS ratio','Clipped','Mean h²','Gain · points [95%]'],replays))
