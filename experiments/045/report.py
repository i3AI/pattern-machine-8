from score import *
from reports.notebook import table,render
results=json.loads((BASE/'summary.json').read_text())
diag=json.loads((BASE/'diagnostic.json').read_text())
records=json.loads((BASE/'examples.json').read_text())
def phase(case,c,p='early',split='all'):return results[case][c][split]['phase'][p]
def pct(x):return f'{100*x:.2f}%'
def ci(x):return f'{100*x[0]:+.2f} [{100*x[1]:+.2f}, {100*x[2]:+.2f}]'
def plot(case):
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" width="530" height="284" viewBox="0 0 530 284" role="img">
<title>{case} · error saved over direct learning by shared evidence</title><rect width="530" height="284" rx="8" fill="#edf3ef"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38">
<text x="15" y="30" font-size="21" font-weight="bold">{case} · first four blocks</text><text x="15" y="55">Forecast error saved by sharing evidence</text>'''
    x=lambda v:148+590*v
    for j in range(0,51,10):
        y=x(j/100)
        col='#72868a' if j==0 else '#c5d6d0'
        s+=f'<path d="M{y} 76V241" stroke="{col}"/><text x="{y}" y="264" text-anchor="middle">{j}%</text>'
    for j,k in enumerate(['Sensor','Both','World','Quiet']):
        v,l,h=phase(case,k)['summary'][2][:3]
        y=95+j*42
        color='#006e6a' if v>=0 else '#b84425'
        s+=f'<text x="15" y="{y+5}">{["Sensor only","Both","World only","Neither"][j]}</text><rect x="{x(min(0,v))}" y="{y-9}" width="{abs(v)*590}" height="18" fill="{color}"/><path d="M{x(l)} {y}H{x(h)}m0 -5v10M{x(l)} {y-5}v10" stroke="#122e38" stroke-width="2"/><circle cx="{x(v)}" cy="{y}" r="4" fill="{color}"/><text x="513" y="{y+5}" text-anchor="end">{v:.1%}</text>'
    return s+'</g></svg>'


def trajectory(case):
    s=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 258" role="img"><title>Shared vs Direct on {case}</title>
<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#122e38"><text x="12" y="23" font-weight="bold">{case} · error saved over Direct</text><rect x="64" y="39" width="416" height="180" fill="#f5e7de"/><text x="685" y="23" text-anchor="middle">Restored</text>'''
    for j in range(0,33,4):
        s+=f'<text x="{64+26*j}" y="243" text-anchor="middle">{j+96}</text>'
    for z in [-.1,0,.2,.4,.5]:
        y=189-292*z
        col='#79938d' if z==0 else '#c9d5d5'
        s+=f'<text x="54" text-anchor="end" y="{y+5}">{z:.0%}</text><path d="M64 {y}H896" stroke="{col}"/>'
    for k,col in [('World','#4558a0'),('Both','#b84425'),('Sensor','#006e6a')]:
        pts=' '.join(f'{77+26*i},{189-292*y:.2f}' for i,y in enumerate(results[case][k]['all']['curves'][2]))
        s+=f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6"/>'
    return s+'</g></svg>'

def diff():
    return table(['World','Comparator','Mean and interval','Wins','Median','Worst','Seed'],
        [[case,m,ci(z),f'{z[3]}/20',f'{100*z[4]:+.2f}',f'{100*z[5]:+.2f}',z[6]]
        for case in CASES for m,z in zip(METHODS,phase(case,'Sensor')['differences']) if m!='Shared'])

def policies(case):
    return table(['Change','Period','Shared interval',*METHODS,'Private'],
        [[c,p,ci(d['summary'][2]),*[pct(x[0]) for x in d['summary']],pct(d['privateSaving'])]
        for c in ['Stable',*CONDITIONS] for p,d in results[case][c]['all']['phase'].items()
        if p not in ('prefix','suffix')])

def scope():
    return table(['World','Change','Addresses','Shared','Own','Informed','Sign agreement','Flips / sensor'],
        [[case,c,split,*[pct(d['summary'][i][0]) for i in (2,1,6)],pct(d['agreement'][2]),f"{d['flips'][2]:.3f}"]
        for case in CASES for c in CONDITIONS for split in SPLITS[1:] for d in [phase(case,c,'early',split)]])
timing=table(['World','Change','First 29','Next 92','Early 4 blocks','Late 12','First return','Late return'],
    [[case,c,*[pct(phase(case,c,p)['summary'][2][0]) for p in ['prefix','suffix','early','late','return','final']]]
    for case in CASES for c in CONDITIONS])
diagtable=table(['World','Change','Method','Missed at first','False at first','Missed over 4','False over 4'],
      [[case,c,m,*[pct(z[0]) for z in diag[case][c][m]['summary']]] for case in CASES for c in ('Sensor','Both') for m in ['Own','Shared']])
comparisons=table(['World','Change','Shared − Direct','Shared − Own','Shared − Shuffle'],
      [[case,c,*[ci(phase(case,c)['differences'][i]) for i in (0,1,4)]] for case in CASES for c in CONDITIONS])
if __name__=='__main__':
    render(BASE,plot('Springs'),dict(records=records,names=METHODS),second=plot('Traffic'),
           comparisons=comparisons,timing=timing,diagnosis=diagtable,scope=scope(),difference=diff(),
           springs=trajectory('Springs'),traffic=trajectory('Traffic'),springtable=policies('Springs'),traffictable=policies('Traffic'))
